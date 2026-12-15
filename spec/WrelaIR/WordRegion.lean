/- Lower a ParIR schedule into ordered regions, including hold refresh. -/
import WrelaIR.WordEffects

namespace WrelaIR
open WrelaLang WrelaCore
namespace WordRegion

/-- Radius-one Morton offsets use one trit per axis. Masked addition
    propagates carries only along that axis. The non-wrap case discards
    out-of-bounds offsets: clamping would duplicate another offset. -/
private def neighborAt (axes side : Nat) (wrap : Bool) (lane : Nat)
    (axis : Nat → Build Nat) : Build (Nat × Nat × Nat) := do
  let z ← emit (.literal 0)
  let one ← emit (.literal 1)
  let two ← emit (.literal 2)
  let mut valid := one
  let mut dest := z
  for d in [:axes] do
    let unit := 2^d
    let mask := (List.range (log2Floor side)).foldl (fun m j => m + unit * 2^(axes*j)) 0
    let bit ← emit (.literal mask)
    let field ← binary .band lane bit
    let inc ← binary .band (← binary .add (← binary .bor lane (← emit (.literal (4294967295 - mask)))) one) bit
    let dec ← binary .band (← binary .sub field one) bit
    let digit ← axis d
    let up ← binary .eq digit two
    let down ← binary .eq digit z
    let shifted ← emit (.choose up inc (← emit (.choose down dec field)))
    dest ← binary .bor dest shifted
    unless wrap do
      let inside ← emit (.choose up (← binary .ne field bit) (← emit (.choose down (← binary .ne field z) one)))
      valid ← binary .band valid inside
  return (lane,dest,← binary .band valid (← binary .ne lane dest))

private def contribution (env : Env) (u v : String) (body : List TypedDynStmt) :
    Build (List (Nat × Nat)) := do
  let mut ctx := env
  let mut out := []
  for st in body do
    match st with
    | .letS _ _ _ name rhs =>
      let val ← lowerExpr ctx 64 rhs
      ctx := {ctx with locals := (name,val) :: ctx.locals}
    | .flux sp _ _ name a b dom ty rhs =>
      unless dom == env.dom && ((a == u && b == v) || (a == v && b == u)) &&
          (ctx.locals.lookup a).isNone && (ctx.locals.lookup b).isNone do
        unsupported sp "Flux requires distinct endpoints in the traversed domain"
      let off ← address ctx sp name ty
      let amount ← lowerExpr ctx 64 rhs
      let old ← match out.lookup off with
        | some reg => pure reg
        | none => emit (.literal 0)
      let next ← binary (if a == u then .sub else .add) old amount
      out := (off,next) :: out.filter (·.1 != off)
    | _ => unsupported (Site.statement st).1 "Parallel neighborhoods require pure bindings and additive transfers"
  return out

/-- Row-major gathers enumerate coordinates at runtime. Clamped duplicates
    disappear by keeping just the in-bounds offset for each destination.
    Wrapped duplicates disappear after the first full period of each axis.
    A masked tap still executes its loads, so every address must be valid. -/
private def gridAt (dims : List Nat) (radius : Nat) (wrap : Bool) (lane : Nat) :
    Build (Nat × Nat × Nat) := do
  let z ← literal 0
  let mut dest := z
  let mut valid ← literal 1
  for (n,i) in dims.zipIdx do
    let stride := (dims.drop (i+1)).prod
    let size ← literal n
    let digit ← emit (.axis i)
    let q ← quotient lane stride
    let coord ← if i == 0 then pure q else do
      binary .sub q (← binary .mul (← quotient q n) size)
    let raw ← binary .sub (← binary .add coord digit) (← literal radius)
    let next ← if wrap then do
        valid ← binary .band valid (← binary .lt digit size)
        binary .sub raw (← binary .mul (← quotient raw n) size)
      else do
        let inside ← binary .lt raw size
        valid ← binary .band valid inside
        -- Keep masked coordinates at the owner. Eager reads on a clipped
        -- face must stay inside the same dependency cone as active taps.
        emit (.choose inside raw coord)
    dest ← binary .add dest (← binary .mul next (← literal stride))
  return (lane,dest,← binary .band valid (← binary .ne lane dest))

/-- Reconstruct the address graph independently of the flux body. A folded
    index, remote read or extra axis cannot be admitted merely because the
    declared radius would fit in workgroup memory. -/
def lineAddresses (r : WordRegion) : Bool := Id.run do
  let some t := r.topology | return false
  unless t.space == .fin r.card && t.boundary != .wrap && t.radius > 0 &&
      t.radius ≤ 3 && r.card > 1 && r.card < 2^28 && r.axes == 1 do return false
  let addressGraph : Build (Nat × Nat × Nat) := do
    gridAt [r.card] t.radius false (← emit .lane)
  let .ok ((center,other,_),g) := addressGraph.run {} | return false
  return r.ops.take g.ops.length == g.ops && r.ops.all fun
    | .axis d => d == 0
    | .gather _ i => i == center || i == other
    | .carry .. | .ordinal | .finish .. | .port .. => false
    | _ => true

private def lowerGather (p : ParProg) (d : TypedDynamicsDecl) (period : Nat)
    (sp : Span) (u v dom : String) (topo : Topology) (body : List TypedDynStmt) : CheckM WordRegion := do
  let (dims,morton) ← match topo.space with
    | .morton3d n => pure ([n,n,n],some n)
    | .morton2d n => pure ([n,n],some n)
    | .fin n => pure ([n],none)
    | .grid2d x y => pure ([x,y],none)
    | .grid3d x y z => pure ([x,y,z],none)
    | _ => CheckM.fail "E9110" sp "Expected a grid or linear neighborhood"
  let axes := dims.length
  let wrap := topo.boundary == .wrap
  let card := spaceCard topo.space
  unless card > 1 && card < 2^28 && topo.radius > 0 && topo.radius ≤ 3 &&
      (p.prog.env.findPool dom).isNone && u != v do
    CheckM.fail "E9110" sp "Need an unmasked word grid with distinct endpoints and radius 1–3"
  if let some side := morton then
    unless isPow2 side && side ≥ 2 && (!wrap || side > 2) && topo.radius == 1 do
      CheckM.fail "E9110" sp "Need a radius-one power-of-two Morton topology with distinct offsets"
  let compile : Build Unit := do
    let lane ← emit .lane
    let (center,other,valid) ← match morton with
      | some side => neighborAt axes side wrap lane (fun i => emit (.axis i))
      | none => gridAt dims topo.radius wrap lane
    let env : Env := { p,dom,card,lane := "",indices := [(u,center),(v,other)] }
    let debits ← contribution env u v body
    let credits ← contribution {env with indices := [(u,other),(v,center)]} u v body
    for (off,a) in debits do
      let some b := credits.lookup off | unsupported sp "Missing reverse transfer"
      let amount ← binary .sub a b
      let gated ← emit (.choose valid amount (← emit (.literal 0)))
      modify fun g => {g with writes := (off,gated) :: g.writes}
  let (_,g) ← compile.run {}
  if g.writes.isEmpty || !g.holds.isEmpty then CheckM.fail "E9110" sp "Expected a snapshot flux"
  let extent := fun n =>
    let k := min topo.radius (n-1)
    if wrap then n * min n (2*topo.radius+1) else n*(2*k+1) - k*(k+1)
  let directed := (dims.map extent).prod - card
  return {name := d.name, span := sp, card, period, ops := g.ops, writes := g.writes,
          requested := g.requested, edges := directed, axes, topology := some topo, blocks := g.blocksRev.reverse}

private def maskAddress (p : ParProg) (sp : Span) (pool : PoolLayoutDesc) (idx : Nat) :
    Build (Nat × Nat × Nat × Nat) := do
  let off ← storage p sp pool.activeMaskCol 4 ((pool.maxCap+31)/32)
  let wordIdx ← binary .shr idx (← literal 5)
  let mask ← binary .shl (← literal 1) (← binary .band idx (← literal 31))
  let bits ← emit (.gather off wordIdx)
  return (off,wordIdx,bits,mask)

private def activeGuard (p : ParProg) (sp : Span) (pool : PoolLayoutDesc) : Build Unit := do
  let (_,_,bits,mask) ← maskAddress p sp pool (← emit .lane)
  let active ← binary .band bits mask
  modify fun g => {g with effect := {g.effect with guardReg := some active}}

/-- One owner walks the free list in program order. All reads are
    bounded even when the head is the full-pool sentinel. -/
private def changePool (p : ParProg) (sp : Span) (pool : PoolLayoutDesc) (alloc : Bool) :
    Build Unit := do
  let countOff ← storage p sp pool.countCol 4 1
  let headOff ← storage p sp pool.freeHeadCol 4 1
  let nextOff ← storage p sp pool.freeNextCol 4 pool.maxCap
  let genOff ← storage p sp pool.genCol 4 pool.maxCap
  let z ← literal 0
  let count ← emit (.gather countOff z)
  let head ← emit (.gather headOff z)
  let cap ← literal pool.maxCap
  let inBounds ← binary .lt head cap
  let idx ← if alloc then emit (.choose inBounds head z) else emit .lane
  let (off,j,bits,mask) ← maskAddress p sp pool idx
  let unit ← literal 1
  let nextCount ← binary (if alloc then .add else .sub) count unit
  let nextHead ← if alloc then emit (.gather nextOff idx) else pure idx
  let bits' ← if alloc then binary .bor bits mask else binary .bxor bits mask
  let valid ← if alloc then do binary .band inBounds (← binary .lt count cap) else binary .band bits mask
  let link ← if alloc then do
      let gen ← emit (.gather genOff idx)
      pure (genOff,idx,← binary .add gen unit)
    else pure (nextOff,idx,head)
  let stores := [(countOff,z,nextCount),(headOff,z,nextHead),(off,j,bits'),link]
  modify fun g => {g with effect := {stores,guardReg := some valid,serial := true}}

private def poolRegion (p : ParProg) (name : String) (sp : Span) (period card : Nat)
    (poolName : String) (alloc : Bool) : CheckM WordRegion := do
  let some pool := p.layout.pools.find? (·.poolName == poolName) |
    CheckM.fail "E9110" sp s!"Missing pool {poolName}"
  unless pool.maxCap > 0 && (alloc || card == pool.maxCap) do
    CheckM.fail "E9110" sp "Invalid pool capacity or iteration domain"
  let (_,g) ← (changePool p sp pool alloc).run {}
  return {name,span := sp,period,card,ops := g.ops,writes := [],requested := g.requested,effect := g.effect,blocks := g.blocksRev.reverse}

/-- A delayed dynamics fires on every entering tick from its first
    activation. Held subexpressions still require their own clock check. -/
def dynamicsClock (p : ParProg) (d : TypedDynamicsDecl) : CheckM (Nat × Nat) := do
  if let some (.delayClock n) := p.prog.env.findClock d.clk then
    unless 0 < n && n < 4294967296 do
      CheckM.fail "E9110" d.span "Delay must fit the positive u32 clock range"
    return (1,n)
  return (← clockPeriod p d.span (.clk d.clk),0)

private def lowerAt (p : ParProg) (d : TypedDynamicsDecl) (si period : Nat) : CheckM WordRegion := do
  let di := p.prog.dynamics.findIdx (·.name == d.name)
  let path := s!"dyn:{d.name}#{di}/s{si}"
  match d.body with
  | [.spawn sp _ _ pool (.lit ..)] => poolRegion p d.name sp period 1 pool true
  | [.forEach sp _ _ lane dom body] =>
    let some card := domainCardOf p.prog.env dom | CheckM.fail "E9110" sp s!"Unknown domain {dom}"
    unless card > 0 do CheckM.fail "E9110" sp s!"{d.name} has an empty iteration domain"
    let pool := p.layout.pools.find? (·.poolName == dom)
    if let [.retire _ _ _ name idx] := body then
      unless name == dom && idx == lane do CheckM.fail "E9110" sp "Retire must use the active lane"
      return ← poolRegion p d.name sp period card name false
    if let [.spawn _ _ _ name (.lit ..)] := body then
      unless pool.isNone do CheckM.fail "E9110" sp "Pool allocation needs a fixed iteration domain"
      return ← poolRegion p d.name sp period card name true
    let compile : Build Unit := do
      if let some pd := pool then activeGuard p sp pd
      lowerBody { p, dom, card, lane, path, scope := d.scope } body
      let g ← get
      for (off,origin) in g.sharedReads do
        if g.writes.any (·.1 == off) || g.effect.stores.any (·.1 == off) ||
            g.effect.stream.any (fun (_,dst,_,_) => dst == off) then
          unsupported origin "Fold reads a column written by this loop. Separate the passes."
      finishHalves
    let (_,g) ← compile.run {}
    if g.writes.isEmpty && g.effect.stores.isEmpty && g.effect.stream.isNone then CheckM.fail "E9110" sp s!"{d.name} produces no writes"
    return ⟨d.name, d.span, card, period, g.ops, g.writes, g.requested, 0, g.holds.reverse,0,false,g.effect,none,0,g.blocksRev.reverse⟩
  | [.forEdge sp _ _ u v edges dom _ body] =>
    let some topo := topologyOfDom p.prog.env edges | CheckM.fail "E9110" sp s!"Unknown topology {edges}"
    let card := spaceCard topo.space
    if topo.radius > 0 && card > 8 then
      match lowerGather p d period sp u v dom topo body with
      | .ok region => return region
      | .error err => if card > 128 then throw err
    -- Bound expansion before constructing the adjacency list. The scalar
    -- lane preserves the declared order even for colliding endpoints.
    unless card ≤ 128 && topo.radius ≤ 3 && (p.prog.env.findPool dom).isNone do
      CheckM.fail "E9110" sp s!"{d.name} exceeds static edge expansion or needs a pool mask"
    let pairs := edgeList topo.space topo.radius topo.boundary
    unless !pairs.isEmpty && pairs.length ≤ 128 do
      CheckM.fail "E9110" sp s!"{d.name} requires 1–128 directed edges"
    let mut g : Graph := {}
    for (i,j) in pairs do
      unless i < card && j < card && i != j do CheckM.fail "E9110" sp "Invalid topology endpoint"
      let env := {p,dom,card,lane := "",endpoints := [(u,i),(v,j)] : Env}
      let (_,next) ← (lowerBody env body).run g
      g := next
      if g.ops.length > 1024 then CheckM.fail "E9110" sp s!"{d.name} exceeds the static word budget"
    if g.writes.isEmpty && g.effect.stores.isEmpty && g.effect.stream.isNone then CheckM.fail "E9110" sp s!"{d.name} produces no writes"
    return ⟨d.name, d.span, 1, period, g.ops, g.writes, g.requested, pairs.length, [],0,false,{},none,0,g.blocksRev.reverse⟩
  | _ => CheckM.fail "E9110" d.span s!"{d.name} needs one dense loop or one bounded edge traversal"


def lower (p : ParProg) (d : TypedDynamicsDecl) (si : Nat := 0) : CheckM WordRegion := do
  let (period,startTick) ← dynamicsClock p d
  let r ← lowerAt p d si period
  return {r with startTick}

/-- Ring state is part of the observable frame. Never conflate an empty pop
    with skipping a push, or a full output with rollback of the input. -/
private def portOffset (p : ParProg) (sp : Span) (cd : ChannelLayoutDesc)
    (name : String) (n : Nat) : Build PortAddress := do
  let some col := p.layout.findCol name | unsupported sp s!"Missing ring column {name}"
  unless col.seg == cd.seg && col.off % 4 == 0 && col.elemBytes * col.card == 4*n &&
      col.off + 4*n ≤ segSizeOf p.layout.memLayout cd.seg do unsupported sp "Invalid ring layout"
  return ⟨cd.seg == .input,col.off,segBaseOf p.layout.memLayout cd.seg + col.off⟩

private def identityStep (p : ParProg) (name : String) (ty : DeclTy) : Bool := Id.run do
  let some f := p.prog.steps.find? (·.name == name) | return false
  let [(arg,t)] := f.params | return false
  if ty != t || f.retTy != t then return false
  match f.body with
  | .var _ _ _ _ v => return arg == v
  | .matchE _ _ _ _ (.var _ _ _ _ v) arms =>
    return arg == v && !arms.isEmpty && arms.all (fun
      | (.variant _ bind,.var _ _ _ _ out) => out == arg && bind != some arg
      | (.wild,.var _ _ _ _ out) => out == arg
      | _ => false)
  | _ => return false

/-- Reserve one pop. The payload and commit registers are evaluated even
    for an empty ring, in which case the payload is zero and both header
    words retain their entering values. -/
private structure Pop where
  count : Nat
  index : Nat
  changes : List (PortAddress × Nat × Nat)

private def reservePop (p : ParProg) (sp : Span) (src : ChannelLayoutDesc) : Build Pop := do
  unless src.seg == .input && src.cap > 0 && isPow2 src.cap do
    unsupported sp "Input needs a nonempty power-of-two ring"
  let z ← literal 0
  let unit ← literal 1
  let ci ← portOffset p sp src src.countCol 1
  let hi ← portOffset p sp src src.headCol 1
  let count ← emit (.port ci z)
  let head ← emit (.port hi z)
  let mask ← literal (src.cap-1)
  let index ← binary .band head mask
  let h ← binary .band (← binary .add index unit) mask
  let changes := [(ci,z,← emit (.choose count (← binary .sub count unit) count)),
                  (hi,z,← emit (.choose count h head))]
  return {count,index,changes}

private def readPop (p : ParProg) (sp : Span) (src : ChannelLayoutDesc) (pop : Pop)
    (field : String) : Build Nat := do
  let col ← portOffset p sp src (src.ringPrefix ++ field) src.cap
  emit (.choose pop.count (← emit (.port col pop.index)) (← literal 0))

/-- One dense owner can consume several independent input rings, then
    use the messages as ordinary locals. A guarded or multiple-consumer
    lowering would not preserve the pop count and is rejected here. -/
private def intake (p : ParProg) (d : TypedDynamicsDecl) : CheckM WordRegion := do
  let pops := d.body.takeWhile (fun | .popChan .. => true | _ => false)
  let [.forEach sp _ _ lane dom body] := d.body.drop pops.length |
    CheckM.fail "E9110" d.span "Expected one input consumer loop after the pops"
  unless domainCardOf p.prog.env dom == some 1 && (p.prog.env.findPool dom).isNone do
    CheckM.fail "E9110" sp "Consuming input requires one dense owner"
  let (period,startTick) ← dynamicsClock p d
  let di := p.prog.dynamics.findIdx (·.name == d.name)
  let path := s!"dyn:{d.name}#{di}/s{pops.length}"
  let compile : Build Unit := do
    let mut locals := []
    let mut consumed := []
    let mut changes := []
    for st in pops do
      let .popChan loc _ _ bind channel _ := st | unsupported sp "Expected an input"
      if consumed.contains channel || bind == lane then
        unsupported loc "Repeated input or shadowed lane requires a separate pass"
      let some src := p.layout.channels.find? (·.chanName == channel) |
        unsupported loc "Missing input channel"
      unless word src.ty do unsupported loc "Input consumer expects an i32 or u32 ring"
      let pop ← reservePop p loc src
      let value ← readPop p loc src pop ""
      changes := pop.changes ++ changes
      consumed := channel :: consumed
      locals := (bind,value) :: locals
    lowerBody {p,dom,card := 1,lane,path,locals} body
    let g ← get
    unless g.effect.guardReg.isNone && g.effect.ports.isEmpty &&
        g.effect.stream.isNone && g.effect.stores.isEmpty && g.holds.isEmpty &&
        g.sharedReads.isEmpty && !g.writes.isEmpty do
      unsupported sp "Input owner needs unguarded same-lane writes"
    finishHalves
    modify fun g => {g with effect := {g.effect with ports := changes}}
  let (_,g) ← compile.run {}
  return {name := d.name,span := d.span,card := 1,period,startTick,ops := g.ops,
          writes := g.writes,requested := g.requested,effect := g.effect,blocks := g.blocksRev.reverse}

private def relay (p : ParProg) (sp : Span) (input output : String) (step : Option String) :
    Build Unit := do
  let some src := p.layout.channels.find? (·.chanName == input) | unsupported sp "Missing input ring"
  let some dst := p.layout.channels.find? (·.chanName == output) | unsupported sp "Missing output ring"
  unless src.seg == .input && dst.seg == .output && src.ty == dst.ty &&
      isPow2 src.cap && isPow2 dst.cap && (word src.ty || step.all (fun name => identityStep p name src.ty)) do
    unsupported sp "Relay requires identical message types, word or identity payloads and power-of-two rings"
  let z ← literal 0
  let unit ← literal 1
  let pop ← reservePop p sp src
  let co ← portOffset p sp dst dst.countCol 1
  let toff ← portOffset p sp dst dst.tailCol 1
  let countOut ← emit (.port co z)
  let tailOut ← emit (.port toff z)
  let room ← binary .lt countOut (← literal dst.cap)
  let om ← literal (dst.cap-1)
  let j ← binary .band tailOut om
  let t ← binary .band (← binary .add tailOut unit) om
  let mut changes := pop.changes ++
    [(co,z,← emit (.choose room (← binary .add countOut unit) countOut)),
     (toff,z,← emit (.choose room t tailOut))]
  let readMsg := readPop p sp src pop
  let writeMsg := fun (field : String) (value : Nat) => do
    let col ← portOffset p sp dst (dst.ringPrefix ++ field) dst.cap
    let old ← emit (.port col j)
    pure (col,j,← emit (.choose room value old))
  if word src.ty then
    let arg ← readMsg ""
    let mut value := arg
    if let some fn := step then
      let some f := p.prog.steps.find? (·.name == fn) | unsupported sp "Missing message transform"
      let [(x,t)] := f.params | unsupported sp "Expected a unary message transform"
      unless t == src.ty && f.retTy == t do unsupported sp "Message transform type mismatch"
      value ← lowerExpr {p,dom := "",card := 1,lane := "",locals := [(x,arg)]} 64 f.body
    changes := (← writeMsg "" value) :: changes
  else
    let .named name := src.ty | unsupported sp "Expected enum message"
    let types := p.prog.raw.items.filterMap fun | .typeDecl d => some d | _ => none
    let some (.enumT variants) := lookupTypeDeclSoa types name | unsupported sp "Missing message schema"
    let raw ← readMsg ".__tag"
    let tag ← emit (.choose (← binary .lt raw (← literal variants.length)) raw z)
    let rawBits ← readMsg ".__payload"
    let mut bits := z
    for ((_,payload),k) in variants.zipIdx do
      let mask ← match payload with
        | some .u32 | some .i32 => literal 4294967295
        | some .u8 | some .i8 => literal 255
        | some .u16 | some .i16 => literal 65535
        | _ => unsupported sp "Expected 1, 2 or 4 byte message payload"
      bits ← emit (.choose (← binary .eq raw (← literal k)) (← binary .band rawBits mask) bits)
    changes := (← writeMsg ".__tag" tag) :: (← writeMsg ".__payload" bits) :: changes
  modify fun g => {g with effect := {ports := changes}}

private def lowerPorts (p : ParProg) (d : TypedDynamicsDecl) :
    CheckM (List WordRegion × List TypedDynStmt × Nat) := do
  let make := fun sp input output step rest n => do
    let (period,startTick) ← dynamicsClock p d
    let (_,g) ← (relay p sp input output step).run {}
    let r := {name := d.name ++ ".relay", span := sp, card := 1, period,startTick,
              ops := g.ops, writes := [], requested := g.requested, effect := g.effect, blocks := g.blocksRev.reverse : WordRegion}
    pure ([r],rest,n)
  match d.body with
  | .popChan sp _ _ bind input _ :: .letS _ _ _ v (.call _ _ _ _ step [.var _ _ _ _ x]) ::
      .pushChan _ _ _ output (.var _ _ _ _ y) :: rest =>
    unless bind == x && v == y do CheckM.fail "E9110" sp "Relay binding mismatch"
    make sp input output (some step) rest 3
  | .popChan sp _ _ bind input _ :: .pushChan _ _ _ output (.var _ _ _ _ x) :: rest =>
    unless bind == x do CheckM.fail "E9110" sp "Relay binding mismatch"
    make sp input output none rest 2
  | .popChan .. :: _ => return ([← intake p d],[],d.body.length)
  | _ => return ([],d.body,0)

private def shearEnergy (p : ParProg) (sp : Span) (base : Nat) (pd : PoolLayoutDesc)
    (axes side : Nat) (wrap : Bool) : Build Nat := do
  let z ← literal 0
  let cap ← literal pd.maxCap
  let active := fun idx => do
    let (_,_,bits,mask) ← maskAddress p sp pd idx
    binary .ne (← binary .band bits mask) z
  let project := fun (idx : Nat) (i : Nat) => do
    emit (.gather base (← binary .add (← binary .shl idx (← literal 7)) i))
  repeatWord z (min pd.maxCap (side^axes)) false fun sum center => do
    let live ← active center
    repeatWord sum (3^axes) false fun acc ord => do
      let digit := fun (d : Nat) => do
        let q ← quotient ord (3^d)
        binary .sub q (← binary .mul (← quotient q 3) (← literal 3))
      let (_,other,valid) ← neighborAt axes side wrap center digit
      let inside ← binary .lt other cap
      let idx ← emit (.choose inside other z)
      let both ← binary .band live (← active idx)
      let keep ← binary .band both (← binary .band valid inside)
      let init ← emit (.choose keep z (← litI (-1)))
      let delta ← repeatWord init 128 true fun count wordIndex => do
        let a ← project center wordIndex
        let b ← project idx wordIndex
        binary .add count (← popCount (← binary .bxor a b))
      binary .add acc (← emit (.choose keep delta z))

private def lawRefresh (p : ParProg) (slot : HoldSlotDesc) : CheckM WordRegion := do
  let sp := slot.span
  for (law,i) in p.prog.laws.zipIdx do
    let .binop _ _ _ _ _ (.unop _ ty _ _ .hold inner) _ := law.expr | continue
    unless slot.structKey == s!"law:{law.name}#{i}/l" do continue
    let .call _ _ _ _ "sheaf_h1" [.sliceAll _ .hv4k _ _ ent dom fld,.var _ _ _ _ edge] := inner |
      CheckM.fail "E9110" sp "Expected a held hypervector edge reduction"
    let some topo := topologyOfDom p.prog.env edge | CheckM.fail "E9110" sp "Missing topology"
    let some pd := p.layout.pools.find? (·.poolName == dom) | CheckM.fail "E9110" sp "Missing active slice"
    let (axes,side) ← match topo.space with
      | .morton3d n => pure (3,n)
      | .morton2d n => pure (2,n)
      | .fin n => pure (1,n)
      | _ => CheckM.fail "E9110" sp "Unsupported reduction topology"
    let wrap := topo.boundary == .wrap
    unless side ≥ 2 && isPow2 side && (!wrap || side > 2) && topo.radius == 1 &&
        slot.card == 1 && (ty == .u32 || ty == .i32) && pd.maxCap ≤ 4096 do
      CheckM.fail "E9110" sp "Unsupported edge reduction bounds"
    let period ← clockPeriod p sp inner.clk
    let build : Build Unit := do
      let base ← storage p sp ("entity." ++ ent ++ "." ++ fld) 512 pd.maxCap
      let dst ← storage p sp slot.colPrefix 4 1
      let reg ← shearEnergy p sp base pd axes side wrap
      modify fun g => {g with writes := [(dst,reg)]}
    let (_,g) ← build.run {}
    return {name := slot.structKey,span := sp,card := 1,period,
            ops := g.ops,writes := g.writes,requested := g.requested,blocks := g.blocksRev.reverse}
  CheckM.fail "E9110" sp s!"Missing hold refresh for {slot.structKey}"

/-- Fuse whole dense loops only when all effects are ordinary same-lane
    column writes. Each loop gets fresh locals, while the register graph
    retains the latest value of every column and its entering load.
    Reject the optimization if any pass can communicate across lanes. -/
private def joinLanes? (p : ParProg) (d : TypedDynamicsDecl) (di : Nat) : Option WordRegion := do
  let .forEach _ _ _ _ dom _ :: _ :: _ := d.body | none
  let card ← domainCardOf p.prog.env dom
  guard (card > 0 && (p.prog.env.findPool dom).isNone)
  let (period,startTick) ← (dynamicsClock p d).toOption
  let mut g : Graph := {}
  for (st,si) in d.body.zipIdx do
    let .forEach _ _ _ lane space body := st | none
    guard (space == dom && body.any (fun | .shear .. | .store .. => true | _ => false))
    let path := s!"dyn:{d.name}#{di}/s{si}"
    let (_,next) ← ((lowerBody {p,dom,card,lane,path,scope := d.scope} body).run g).toOption
    guard (next.halves.isEmpty && next.effect.stores.isEmpty && next.effect.stream.isNone &&
      next.effect.ports.isEmpty && next.effect.guardReg.isNone &&
      next.ops.all (fun | .gather .. | .port .. | .axis .. => false | _ => true))
    g := next
  guard (!g.writes.isEmpty)
  return {name := d.name,span := d.span,card,period,startTick,ops := g.ops,writes := g.writes,
          requested := g.requested,holds := g.holds.reverse,blocks := g.blocksRev.reverse}

/-- A static edge can name an interior word of a column, while a dense
    loop names its base. Compare column identities across barriers. -/
private def owner (p : ParProg) (off : Nat) : Nat :=
  match p.layout.columns.find? (fun c => c.seg == .state && c.off ≤ off && off < c.off+c.bytes) with
  | some c => c.off
  | none => off

/-- Sample the final dynamics state on the source clock, after all consumers
    have read the old slots. Unhandled law or probe slots block emission. -/
def lowerProgram (p : ParProg) : CheckM (List WordRegion) := do
  let mut raw := []
  unless p.advanceTick && p.refreshHolds == !p.layout.holdSlots.isEmpty &&
      p.stmts.length == p.prog.dynamics.length do
    CheckM.fail "E9110" p.prog.span "Missing clock, hold, or commit boundary"
  for ((st,d),di) in (p.stmts.zip p.prog.dynamics).zipIdx do
    let .clockGate clk [.snapshot [] [], kernel] := st |
      CheckM.fail "E9110" d.span "Expected one kernel and an entering snapshot"
    let expected := if p.prog.env.findClock d.clk == some .rate1x then ClockCond.always else .clk d.clk
    unless clk == expected do CheckM.fail "E9110" d.span "Unexpected ParIR clock"
    let d ← match kernel with
      | .seqKernel sk => do
        unless sk.dynIdx == di && sk.ownerName == d.name && sk.stmts == d.body do
          CheckM.fail "E9110" d.span "Displaced sequential kernel"
        pure {d with body := sk.stmts}
      | .parShear space pool col op (.varExpr v rhs path) => do
        let .parShear sk pm dst k (.varExpr x e src) := lowerDynBodyToParStmt p.prog p.layout d di |
          CheckM.fail "E9110" d.span "Missing shear source"
        unless space == sk && pool == pm && col == dst && op == k && x == v && e == rhs && src == path do
          CheckM.fail "E9110" d.span "Displaced shear"
        pure d
      | .parEdgeFlux topo col (.edgeExpr u v qty path) => do
        let .parEdgeFlux t dst (.edgeExpr x y e src) := lowerDynBodyToParStmt p.prog p.layout d di |
          CheckM.fail "E9110" d.span "Missing flux source"
        unless topo == t && col == dst && x == u && y == v && e == qty && src == path do
          CheckM.fail "E9110" d.span "Displaced edge kernel"
        pure d
      | _ => CheckM.fail "E9110" d.span "Unsupported ParIR kernel"
    if let some joined := joinLanes? p d di then
      raw := joined :: raw
      continue
    let mut earlier := []
    let (ports,body,offset) ← lowerPorts p d
    raw := ports.reverse ++ raw
    for (st,i) in body.zipIdx do
      let r ← lower p {d with body := [st]} (i+offset)
      -- A loop may see earlier current writes, but a prev-read may not
      -- accidentally take its snapshot after a conflicting split.
      let reads := r.ops.filterMap fun | .load off | .gather off _ => some off | _ => none
      if reads.any (fun off => earlier.contains (owner p off)) then
        CheckM.fail "E9110" r.span "Overlapping data columns need a retained dynamics snapshot"
      let poolMasks := p.layout.pools.filterMap fun pd => (p.layout.findCol pd.activeMaskCol).map (·.off)
      let written := r.writes.map Prod.fst ++ (r.effect.stores.map Prod.fst).filter (!poolMasks.contains ·) ++
        (r.effect.stream.map (·.2.1)).toList
      earlier := written.map (owner p) ++ earlier
      raw := r :: raw
  raw := raw.reverse
  let rs := raw.flatMap fun r =>
    if r.axes == 0 then [r] else
      [r,{ name := r.name ++ ".commit", span := r.span, period := r.period, startTick := r.startTick, card := r.card,
           ops := r.writes.map (fun w => WordOp.load w.1),
           writes := r.writes.zipIdx.map (fun (w,i) => (w.1,i)),
           copyBack := true, requested := r.writes.length }]
  let updates := rs.flatMap (·.holds)
  let mut refresh := []
  for slot in p.layout.holdSlots do
    if slot.structKey.startsWith "law:" then
      refresh := (← lawRefresh p slot) :: refresh
      continue
    let [h] := updates.filter (·.slot.structKey == slot.structKey) |
      CheckM.fail "E9110" slot.span s!"No unique hold refresh for {slot.structKey}"
    refresh := { name := slot.structKey, span := slot.span, card := slot.card,
                 period := h.period, ops := [.load h.src], writes := [(h.dst,0)],
                 requested := 1 : WordRegion } :: refresh
  return rs ++ refresh.reverse

end WordRegion
end WrelaIR
