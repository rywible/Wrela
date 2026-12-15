/- Word streams, ordered table commits and loop-body lowering. -/
import WrelaIR.WordOptics

namespace WrelaIR
open WrelaLang WrelaCore
namespace WordRegion

private abbrev Hyper := Nat → Build Nat

private def hyperIndex (wordIdx : Nat) : Build Nat := do
  binary .add (← binary .shl (← emit .lane) (← literal 7)) wordIdx

/-- Project a pure hypervector expression at a requested word. Scalar
    parameters are captured at the binding, before intervening shears. -/
private def hyper (env : Env) (scalar : Env → TypedExpr → Build Nat)
    (vars : List (String × Hyper)) : Nat → TypedExpr → Build Hyper
  | 0,e => unsupported e.span "Hypervector expression exceeds depth budget"
  | fuel+1,e => do
    match e with
    | .var sp _ _ _ name =>
      let some v := vars.lookup name | unsupported sp s!"Missing vector {name}"
      return v
    | .indexGet sp .hv4k _ _ name dom (.var _ _ _ _ lane) =>
      unless dom == env.dom && lane == env.lane do unsupported sp "Cross-lane hypervector"
      let off ← storage env.p sp ("field." ++ name) 512 env.card
      let version := (← get).effect.stream.isSome
      return fun i => do
        if let some (_,dst,_,_) := (← get).effect.stream then
          if !version && off == dst then unsupported sp "Captured vector crosses a write"
        emit (.gather off (← hyperIndex i))
    | .entityField sp .hv4k _ _ name dom (.var _ _ _ _ lane) fld =>
      unless dom == env.dom && lane == env.lane do unsupported sp "Cross-lane hypervector"
      let off ← storage env.p sp ("entity." ++ name ++ "." ++ fld) 512 env.card
      let version := (← get).effect.stream.isSome
      return fun i => do
        if let some (_,dst,_,_) := (← get).effect.stream then
          if !version && off == dst then unsupported sp "Captured vector crosses a write"
        emit (.gather off (← hyperIndex i))
    | .ifE _ .hv4k _ _ cond yes no =>
      -- Capture once when the vector is bound. Only pure, total branches
      -- can be projected. Both remain subject to stream-alias checks.
      let flag ← scalar (env.child "c") cond
      let t ← hyper (env.child "t") scalar vars fuel yes
      let f ← hyper (env.child "e") scalar vars fuel no
      return fun i => do emit (.choose flag (← t i) (← f i))
    | .call _ _ _ _ "permute" [a,k] =>
      let arg ← hyper (env.child "arg0") scalar vars fuel a
      let n ← scalar (env.child "arg1") k
      let shift ← binary .band n (← literal 31)
      let offset ← binary .shr n (← literal 5)
      return fun i => do
        let mask ← literal 127
        let j ← binary .band (← binary .sub i offset) mask
        let low ← binary .shl (← arg j) shift
        let prev ← binary .band (← binary .sub j (← literal 1)) mask
        let amount ← binary .band (← neg shift) (← literal 31)
        let high ← binary .shr (← arg prev) amount
        emit (.choose shift (← binary .bor low high) low)
    | .call _ _ _ _ "xor_bind" [a,b] =>
      let x ← hyper (env.child "arg0") scalar vars fuel a
      let y ← hyper (env.child "arg1") scalar vars fuel b
      return fun i => do binary .bxor (← x i) (← y i)
    | .call _ _ _ _ "bundle_maj" [a,b,c] =>
      let x ← hyper (env.child "arg0") scalar vars fuel a
      let y ← hyper (env.child "arg1") scalar vars fuel b
      let z ← hyper (env.child "arg2") scalar vars fuel c
      return fun i => do
        let l ← x i
        let m ← y i
        let r ← z i
        binary .bor (← binary .band l m) (← binary .band (← binary .bor l m) r)
    | .call sp _ _ _ name args =>
      let some f := env.p.prog.steps.find? (·.name == name) | unsupported sp s!"Unsupported vector call {name}"
      unless f.params.length == args.length && f.params.all (·.2 == .hv4k) do
        unsupported sp "Expected hypervector arguments"
      let mut params := []
      for (((param,_),arg),ix) in (f.params.zip args).zipIdx do
        let value ← hyper (env.child s!"arg{ix}") scalar vars fuel arg
        params := (param,value) :: params
      hyper env (fun _ expr => unsupported expr.span "Unbound scalar inside vector step") params fuel f.body
    | _ => unsupported e.span "Unsupported hypervector expression"

def popCount (v : Nat) : Build Nat := do
  let a ← binary .sub v (← binary .band (← binary .shr v (← literal 1)) (← literal 1431655765))
  let mask ← literal 858993459
  let b ← binary .add (← binary .band a mask) (← binary .band (← binary .shr a (← literal 2)) mask)
  let c ← binary .band (← binary .add b (← binary .shr b (← literal 4))) (← literal 252645135)
  binary .shr (← binary .mul c (← literal 16843009)) (← literal 24)

private def hamming (x y : Hyper) : Build Nat := do
  repeatWord (← literal 0) 128 false fun sum i => do
    binary .add sum (← popCount (← binary .bxor (← x i) (← y i)))

/-- A serial owner probes the table in source order. Power-of-two
    capacities depend only on the low word of the 64-bit FNV recurrence. -/
private def put (p : ParProg) (sp : Span) (name : String) (card key value : Nat) : Build Nat := do
  let some hd := p.layout.htables.find? (·.tableName == name) | unsupported sp "Missing table"
  unless isPow2 hd.cap && hd.cap ≤ 2147483648 && hd.keyTy == .u32 && hd.valTy == .u32 &&
      hd.probeBound > 0 && hd.probeBound ≤ 4096 && (← get).effect.guardReg.isNone do
    unsupported sp "Need a bounded power-of-two u32 table in a dense domain"
  let okOff ← storage p sp hd.occupiedCol 4 ((hd.cap+31)/32)
  let keyOff ← storage p sp hd.keyPrefix 4 hd.cap
  let valOff ← storage p sp hd.valPrefix 4 hd.cap
  -- An earlier 128-word XOR stream commits at each loop iteration.
  -- The insertion guard owns only the three deferred table stores. Check
  -- the physical extents before allowing the two effects to share a lane.
  if let some (_,dst,_,_) := (← get).effect.stream then
    let disjoint := fun (off words : Nat) => decide
      (dst + 512*card ≤ off ∨ off + 4*words ≤ dst)
    unless disjoint okOff ((hd.cap+31)/32) && disjoint keyOff hd.cap &&
        disjoint valOff hd.cap do
      unsupported sp "Table storage overlaps the vector stream"
  let hash ← hashWord key
  let empty ← literal hd.cap
  let picked ← repeatWord empty hd.probeBound false fun acc step => do
    let idx ← binary .band (← binary .add hash step) (← literal (hd.cap-1))
    let flags ← emit (.gather okOff (← binary .shr idx (← literal 5)))
    let flag ← binary .shl (← literal 1) (← binary .band idx (← literal 31))
    let free ← binary .eq (← binary .band flags flag) (← literal 0)
    let same ← binary .eq (← emit (.gather keyOff idx)) key
    let first ← binary .band (← binary .eq acc empty) (← binary .bor free same)
    emit (.choose first idx acc)
  let success ← binary .ne picked empty
  let idx ← emit (.choose success picked (← literal 0))
  let wi ← binary .shr idx (← literal 5)
  let flags ← emit (.gather okOff wi)
  let flag ← binary .shl (← literal 1) (← binary .band idx (← literal 31))
  let stores := [(okOff,wi,← binary .bor flags flag),(keyOff,idx,key),(valOff,idx,value)]
  modify fun g => {g with effect := {g.effect with serial := true, stores, guardReg := some success}}
  return success
def lowerBody (env : Env) (body : List TypedDynStmt) : Build Unit := do
  let mut ctx := env
  let mut vectors : List (String × Hyper) := []
  let scalar := fun (ctx : Env) (vars : List (String × Hyper)) (expr : TypedExpr) => do
    match expr with
    | .call _ _ _ _ "hamming" [a,b] =>
      let x ← hyper (ctx.child "arg0") (fun c => lowerExpr c 64) vars 64 a
      let y ← hyper (ctx.child "arg1") (fun c => lowerExpr c 64) vars 64 b
      hamming x y
    | _ => lowerExpr ctx 64 expr
  let mut tableDone := false
  for (st,i) in body.zipIdx do
    if tableDone then unsupported (Site.statement st).1 "Table update needs a final commit boundary"
    ctx := {ctx with path := (env.child s!"s{i}").child "rhs" |>.path}
    match st with
    | .letS _ _ _ name (.call sp _ _ _ "ht_put" [.var _ _ _ _ table,key,value]) =>
      let g ← get
      unless g.writes.isEmpty && g.effect.stores.isEmpty && g.effect.ports.isEmpty do
        unsupported sp "Separate table and field stores"
      let k ← lowerExpr ctx 64 key
      let v ← scalar ctx vectors value
      let success ← put ctx.p sp table ctx.card k v
      ctx := {ctx with locals := (name,success) :: ctx.locals}
      tableDone := true
    | .letS _ _ _ name val =>
      if packedWords val.ty > 0 then
        let packet ← lowerPacket ctx (fun c => lowerExpr c 64) val
        ctx := {ctx with packetVars := (name,packet) :: ctx.packetVars}
        continue
      if val.ty == .hv4k then
        let v ← hyper ctx (fun c => lowerExpr c 64) vectors 64 val
        vectors := (name,v) :: vectors
        continue
      let slot ← scalar ctx vectors val
      ctx := { ctx with locals := (name,slot) :: ctx.locals }
    | .store sp _ _ name idx ty rhs =>
      unless idx == ctx.lane && (ctx.locals.lookup idx).isNone do
        unsupported sp "Cross-lane store"
      if packedWords ty > 0 then
        let off ← packetBase ctx sp name ctx.dom idx ty
        if let .call _ (.fiber8 .i16) _ _ "sdf_luma8" args := rhs then
          let g ← get
          unless i + 1 == body.length && g.effect.stream.isNone && g.effect.guardReg.isNone &&
              g.writes.isEmpty && g.effect.stores.isEmpty do
            unsupported sp "Optical blocks require a final dense store in their own pass"
          lowerOpticalBlock ctx sp off args
          continue
        let words ← lowerPacket ctx (fun c => lowerExpr c 64) rhs
        let mut pending := []
        for (v,j) in words.toList.zipIdx do
          pending := (off,← pairIndex j (packedWords ty),v) :: pending
        modify fun g => {g with
          packets := (off,words) :: g.packets.filter (·.1 != off)
          effect := {g.effect with stores := pending ++ g.effect.stores.filter (·.1 != off)}}
        continue
      if halfField ty then
        -- The RHS may read any component of the old vector. Compute all
        -- components before making even the first one visible.
        let mut pending := []
        for component in (if halfScalar ty then [""] else ["x","y","z"]) do
          let c := {ctx with component}
          let off ← packedAddress c sp ("field." ++ name) idx ty
          let value ← lowerExpr c 64 rhs
          pending := (off,value) :: pending
        for (off,value) in pending do
          modify fun g => {g with
            halves := off :: g.halves
            writes := (off,value) :: g.writes.filter (·.1 != off)}
        continue
      let off ← match ty with
        | .idx dest => indexStorage ctx sp name dest
        | _ => address ctx sp name ty
      let value ← scalar ctx vectors rhs
      modify fun g => {g with writes := (off,value) :: g.writes.filter (·.1 != off)}
    | .shear sp _ _ target ty op rhs =>
      if ty == .hv4k then
        let (name,lane) ← match target with
          | .fieldT n j => pure ("field." ++ n,j)
          | .entityT n j fld => pure ("entity." ++ n ++ "." ++ fld,j)
          | _ => unsupported sp "Expected a vector field"
        unless lane == ctx.lane && op == .xorEq && (← get).effect.stream.isNone do
          unsupported sp "Expected a single same-lane vector XOR"
        let off ← storage ctx.p sp name 512 ctx.card
        let project ← hyper ctx (fun c => lowerExpr c 64) vectors 64 rhs
        let _ ← repeatWord (← literal 0) 128 false fun acc j => do
          let index ← hyperIndex j
          let old ← emit (.gather off index)
          let rhsWord ← project j
          if (← get).ops.drop (old+1) |>.any (fun | .gather src _ => src == off | _ => false) then
            unsupported sp "Streaming self-dependence requires a retained vector snapshot"
          let bits ← binary .bxor old rhsWord
          let new ← match (← get).effect.guardReg with
            | none => pure bits
            | some active => emit (.choose active bits old)
          modify fun g => {g with effect := {g.effect with stream := some (acc,off,index,new)}}
          return new
        continue
      if halfField ty then
        let (name,idx) ← match target with
          | .fieldT name idx => pure ("field." ++ name,idx)
          | .entityT name idx fld => pure ("entity." ++ name ++ "." ++ fld,idx)
          | _ => unsupported sp "Unsupported fixed-point target"
        for component in (if halfScalar ty then [""] else ["x","y","z"]) do
          let c := {ctx with component}
          let off ← packedAddress c sp name idx ty
          let a ← readHalf off false
          let b ← lowerExpr c 64 rhs
          let v ← if op == .addEq then do sat16 (← binary .add a b) else binary .bxor a b
          modify fun g => {g with halves := off :: g.halves, writes := (off,v) :: g.writes.filter (·.1 != off)}
        continue
      let .fieldT name idx := target | unsupported sp "Expected a word column"
      unless idx == env.lane && (ctx.locals.lookup idx).isNone do unsupported sp "Cross-lane write"
      let off ← address ctx sp name ty
      let a ← read off false
      let b ← scalar ctx vectors rhs
      let v ← binary (if op == .addEq then .add else .bxor) a b
      modify fun g => {g with writes := (off,v) :: g.writes.filter (·.1 != off)}
    | .flux sp _ _ name u v dom ty qty =>
      let some i := env.endpoints.lookup u | unsupported sp "Missing flux source"
      let some j := env.endpoints.lookup v | unsupported sp "Missing flux destination"
      unless i != j && dom == env.dom && (ctx.locals.lookup u).isNone && (ctx.locals.lookup v).isNone do
        unsupported sp "Invalid flux endpoints"
      let off ← address env sp name ty
      let q ← lowerExpr ctx 64 qty
      let a ← read (off + 4*i) false
      let b ← read (off + 4*j) false
      let debit ← binary .sub a q
      let credit ← binary .add b q
      modify fun g => {g with
        writes := (off + 4*i,debit) :: (off + 4*j,credit) ::
          g.writes.filter (fun x => x.1 != off + 4*i && x.1 != off + 4*j)}
    | .forEach sp .. | .forEdge sp .. => unsupported sp "Nested iteration requires another region"
    | .pushChan sp .. | .popChan sp .. => unsupported sp "Channel operations require ordered queues"
    | .spawn sp .. | .retire sp .. => unsupported sp "Pool mutation requires an active mask"

end WordRegion
end WrelaIR
