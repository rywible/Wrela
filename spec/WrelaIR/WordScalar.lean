/- Pure scalar expressions, wide integer geometry and bounded ray queries. -/
import WrelaIR.WordGraph

namespace WrelaIR
open WrelaLang WrelaCore
namespace WordRegion

private def magnitude (a : Nat) : Build Nat := do
  emit (.choose (← binary .lt a (← literal 0) true) (← neg a) a)
private def extremum (low : Bool) (a b : Nat) : Build Nat := do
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

private def length3 (x y z : Nat) : Build Nat := do
  let x ← magnitude x
  let y ← magnitude y
  let z ← magnitude z
  let sum ← addWide (← addWide (← mulWide x x) (← mulWide y y)) (← mulWide z z)
  repeatWord (← literal 0) 21 false fun acc i => do
    let bit ← binary .shl (← literal 1) (← binary .sub (← literal 20) i)
    let trial ← binary .bor acc bit
    let sq ← mulWide trial trial
    let ok ← binary .bor (← binary .lt sq.2 sum.2)
      (← binary .band (← binary .eq sq.2 sum.2) (← binary .le sq.1 sum.1))
    emit (.choose ok trial acc)

private def foldPeriod (v d : Nat) : Build Nat := do
  if d == 0 then return v
  let q ← quotient (← binary .add v (← literal (d/2))) d
  binary .sub v (← binary .mul q (← literal d))

private def rotated (x y z : Nat) (a b c : Int) (n : Nat) : Build Nat := do
  let ax ← binary .mul x (← litI a)
  let byVal ← binary .mul y (← litI b)
  let cz ← binary .mul z (← litI c)
  quotient (← binary .add ax (← binary .add byVal cz)) n

private def resolveShape (sh : ShapeDecl) : ShapeExpr :=
  let rec subst (env : List (String × ShapeExpr)) : ShapeExpr → ShapeExpr
    | .varS sp name => (env.lookup name).getD (.varS sp name)
    | .moveS sp a x y z => .moveS sp (subst env a) x y z
    | .rotorS sp a x y z s => .rotorS sp (subst env a) x y z s
    | .repS sp a x y z => .repS sp (subst env a) x y z
    | .unionS sp a b => .unionS sp (subst env a) (subst env b)
    | .interS sp a b => .interS sp (subst env a) (subst env b)
    | .diffS sp a b => .diffS sp (subst env a) (subst env b)
    | other => other
  let env := sh.lets.foldl (fun acc (n,a) => (n,subst acc a) :: acc) []
  subst env sh.body

private def distanceCode (x y z : Nat) : ShapeExpr → Build Nat
  | .varS sp _ => unsupported sp "Unresolved shape"
  | .sphereS _ r => do binary .sub (← length3 x y z) (← literal r)
  | .boxS _ a b c => do
    let dx ← binary .sub (← magnitude x) (← literal a)
    let dy ← binary .sub (← magnitude y) (← literal b)
    let dz ← binary .sub (← magnitude z) (← literal c)
    extremum false dx (← extremum false dy dz)
  | .moveS _ part a b c => do
    distanceCode (← binary .sub x (← litI a)) (← binary .sub y (← litI b)) (← binary .sub z (← litI c)) part
  | .repS _ part a b c => do
    distanceCode (← foldPeriod x a) (← foldPeriod y b) (← foldPeriod z c) part
  | .rotorS _ part rx ry rz s => do
    let (a,b,c) := (-rx,-ry,-rz)
    let n := (s*s+a*a+b*b+c*c).toNat
    if n == 0 then return ← distanceCode x y z part
    let i ← rotated x y z (s*s+a*a-b*b-c*c) (2*(a*b-s*c)) (2*(a*c+s*b)) n
    let j ← rotated x y z (2*(a*b+s*c)) (s*s-a*a+b*b-c*c) (2*(b*c-s*a)) n
    let k ← rotated x y z (2*(a*c-s*b)) (2*(b*c+s*a)) (s*s-a*a-b*b+c*c) n
    distanceCode i j k part
  | .unionS _ a b => do extremum true (← distanceCode x y z a) (← distanceCode x y z b)
  | .interS _ a b => do extremum false (← distanceCode x y z a) (← distanceCode x y z b)
  | .diffS _ a b => do extremum false (← distanceCode x y z a) (← neg (← distanceCode x y z b))

private def distanceBound (bound : Nat) : ShapeExpr → Option Nat
  | .sphereS _ r => do
    guard (bound ≤ 1048576 && r ≤ 1048576)
    return max (2*bound) r
  | .boxS _ a b c => do
    let limit := max bound (max a (max b c))
    guard (limit ≤ 1048576)
    return limit
  | .moveS _ p x y z => distanceBound (bound + max x.natAbs (max y.natAbs z.natAbs)) p
  | .repS _ p a b c => do
    guard (bound ≤ 1048576 && max a (max b c) ≤ 1048576)
    distanceBound bound p
  | .rotorS _ p x y z s => do
    let n := (x*x+y*y+z*z+s*s).toNat
    guard (3 * max 1 n * bound ≤ 2147483647)
    distanceBound (3*bound) p
  | .unionS _ a b | .interS _ a b | .diffS _ a b => do
    return max (← distanceBound bound a) (← distanceBound bound b)
  | .varS .. => none

private def direction : TypedExpr → Option Int
  | .lit _ _ _ _ n => some n
  | .unop _ _ _ _ .neg (.lit _ _ _ _ n) => some (-Int.ofNat n)
  | _ => none

private def march (sp : Span) (sh : ShapeDecl) (x y z : Nat) (dir : TypedExpr) (steps : Nat) :
    Build Nat := do
  let .vec3Lit _ .fix16 _ _ dx dy dz := dir | unsupported sp "Expected constant Q8.8 direction"
  let (some a,some b,some c) := (direction dx,direction dy,direction dz) |
    unsupported sp "Dynamic ray direction has no interval bound"
  let scene := resolveShape sh
  let some step := distanceBound 49152 scene | unsupported sp "Ray scene outside exact arithmetic range"
  unless max a.natAbs (max b.natAbs c.natAbs) ≤ 256 && steps ≤ 4096 &&
      (distanceBound (49152 + step) scene).isSome do unsupported sp "Unbounded ray or step count"
  if steps == 0 then return ← litI (-1)
  let result ← repeatWord (← literal 0) steps true fun t _ => do
    let point := fun (v : Nat) (d : Int) => do
      binary .add v (← quotient (← binary .mul t (← litI d)) 256)
    let dist ← distanceCode (← point x a) (← point y b) (← point z c) scene
    let hit ← binary .le dist (← literal 0) true
    let miss ← binary .gt t (← literal 16384)
    let next ← emit (.choose miss (← litI (-1)) (← binary .add dist t))
    emit (.choose hit (← binary .sub (← litI (-2)) t) next)
  let value ← binary .sub (← litI (-2)) result
  sign16 (← emit (.choose (← binary .lt result (← literal 0) true) value (← litI (-1))))

def lowerExpr (env : Env) : Nat → TypedExpr → Build Nat
  | 0, e => unsupported e.span "Expression exceeds the lowering depth budget"
  | f+1, e => do
    match e with
    | .boolLit _ _ _ b => emit (.literal (if b then 1 else 0))
    | .lit sp ty _ _ n =>
      if ty == .fix16 then return ← sign16 (← literal (n % 65536))
      unless word ty do unsupported sp "Expected a 32-bit literal"
      emit (.literal (n % 2^32))
    | .var sp _ _ _ name =>
      if let some slot := env.locals.lookup name then return slot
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
    | .indexGet sp ty _ _ name dom (.var _ _ _ _ i) =>
      unless dom == env.dom && (env.locals.lookup i).isNone do
        unsupported sp "Cross-domain or shadowed field index"
      if ty == .fix16 || ty == .vec3 .fix16 then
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
      if ty == .fix16 then sign16 neg else pure neg
    | .unop _ _ _ _ .bitNot arg => binary .bxor (← emit (.literal 4294967295)) (← lowerExpr (env.child "a") f arg)
    | .unop _ _ _ _ .not arg => binary .eq (← emit (.literal 0)) (← lowerExpr (env.child "a") f arg)
    | .binop sp _ _ _ op left right =>
      if left.ty == .fix16 then
        let a ← lowerExpr (env.child "l") f left
        let b ← lowerExpr (env.child "r") f right
        match op with
        | .add => return ← sat16 (← binary .add a b)
        | .sub => return ← sat16 (← binary .sub a b)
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
      | _ => unsupported sp s!"Unsupported word operator {repr op}"
    | .matchE sp _ _ _ scrut arms =>
      let key ← lowerExpr (env.child "s") f scrut
      let mut result ← literal 0
      for ((pat,rhs),i) in arms.zipIdx.reverse do
        let val ← lowerExpr (env.child s!"arm{i}") f rhs
        match pat with
        | .wild => result := val
        | .lit n =>
          let limit := if scrut.ty == .i32 then 2^31 else if scrut.ty == .fix16 then 2^15 else 2^32
          if n < limit then result ← emit (.choose (← binary .eq key (← literal n)) val result)
        | .boolLit b => result ← emit (.choose key (if b then val else result) (if b then result else val))
        | _ => unsupported sp "Only integer literal and wildcard cases are word matches"
      return result
    | .repeatE sp _ _ _ n name init body =>
      let v ← lowerExpr (env.child "i") f init
      if n == 0 then return v
      unless n ≤ 4096 do unsupported sp "Repeat exceeds direct budget"
      repeatWord v n false fun acc _ =>
        lowerExpr {env.child "b" with locals := (name,acc) :: env.locals} f body
    | .ifE _ _ _ _ c a b =>
      -- Both branches must be pure and total in this region language.
      emit (.choose (← lowerExpr (env.child "c") f c) (← lowerExpr (env.child "t") f a) (← lowerExpr (env.child "e") f b))
    | .letE _ _ _ _ name val body =>
      let slot ← lowerExpr (env.child "v") f val
      lowerExpr {env.child "b" with locals := (name,slot) :: env.locals} f body
    | .call _ _ _ _ "to_fix16" [x] => sign16 (← lowerExpr (env.child "arg0") f x)
    | .call _ _ _ _ "to_i32" [x] | .call _ _ _ _ "to_u32" [x] => lowerExpr (env.child "arg0") f x
    | .call sp ty _ _ "clamp" [x,lo,hi] =>
      unless word ty || ty == .fix16 do unsupported sp "Expected numeric clamp"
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
      march sp sh x y z dir count
    | .call sp _ _ _ name args =>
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
      unless args.length == step.params.length do unsupported sp "Step arity mismatch"
      let mut vals := []
      for (arg,i) in args.zipIdx do
        let reg ← lowerExpr (env.child s!"arg{i}") f arg
        vals := reg :: vals
      lowerExpr {env with locals := (step.params.map Prod.fst).zip vals.reverse} f step.body
    | _ => unsupported e.span s!"Unsupported word expression of type {repr e.ty}"

end WordRegion
end WrelaIR
