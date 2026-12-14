import WrelaSpec.DefectCore
import WrelaSpec.SheafMera
import WrelaSpec.LandauerGodel

/-!
# Phase 21 Part A: Three-Tier Kolmogorov Factorization & Deterministic Flash Offloading

Formalizes:
1. `FactoredBrain`: three-tier Kolmogorov factorization (`proceduralGen`,
   `sharedMotifs` via E8/tANS/DAG, and sparse `plasticDeltas`) with lazy
   active-neuron decay `decayLazy (v, nowTick - lastTick)`.
2. `lazy_decay_equiv_dense`: updating idle neuron state lazily on wake produces
   bit-identical materialized `FactoredBrain`, full canonical serialized bytes
   (covering `proceduralGen`, `sharedMotifs`, `decayShift`, `curTick`, and all
   `plasticDeltas`), and `stateHashBytes` as dense per-tick decay.
3. `FlashSlab`, `HoloDefectEntry`, bounded RAM LRU `FlashCache`, and the
   deterministic `T + max 1 K` tick-delay contract (`flash_delay_contract_deterministic`):
   physical NVMe/OPFS latency variations never alter `stateHashBytes`.
4. `mkVerifiedHoloDefectEntry` + `zero_ssd_defect_bypass_sound`: instantiates
   `DefectM 0` over RAM-resident `HoloTree` syndrome `defectMask := envelopeWord ^^^ coldWord`
   so `defectMask = 0` holds iff `envelopeWord = coldWord`, bypassing cold slab
   I/O with bit-exact preservation of output and `stateHashBytes`.

Strict TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`, `Float`,
`partial`, `unsafe`, `opaque`, `extern`.
-/

namespace WrelaSpec

/-! ## 1. Lazy Active-Neuron Decay & `FactoredBrain` -/

/-- One tick of deterministic integer decay on a 32-bit plastic weight/activity:
    `v - (v >>> decayShift)`. Pure total integer function. -/
def decayStep (decayShift : Nat) (v : BitVec 32) : BitVec 32 :=
  v - (v >>> decayShift)

/-- Apply `dt` ticks of decay lazily in one closed step (`decayStep^[dt] v`). -/
def decayLazy (decayShift : Nat) (v : BitVec 32) : Nat → BitVec 32
  | 0 => v
  | dt + 1 => decayStep decayShift (decayLazy decayShift v dt)

theorem decayLazy_zero (s : Nat) (v : BitVec 32) :
    decayLazy s v 0 = v := rfl

theorem decayLazy_succ (s : Nat) (v : BitVec 32) (dt : Nat) :
    decayLazy s v (dt + 1) = decayStep s (decayLazy s v dt) := rfl

/-- Composition law: decaying by `a` ticks and then by `b` ticks equals decaying
    by `a + b` ticks directly. -/
theorem decayLazy_add (s : Nat) (v : BitVec 32) (a b : Nat) :
    decayLazy s (decayLazy s v a) b = decayLazy s v (a + b) := by
  induction b with
  | zero => simp [decayLazy]
  | succ b ih =>
      rw [Nat.add_succ]
      simp only [decayLazy, ih]
      rfl

/-- One sparse plastic neuron entry with its value and last-updated tick. -/
structure PlasticNeuron where
  neuronId : Nat
  value    : BitVec 32
  lastTick : Nat
  deriving DecidableEq, Repr

/-- Three-tier Kolmogorov factored deterministic model state:
    - Tier 1 (`proceduralGen`): 64-bit deterministic procedural law seed
    - Tier 2 (`sharedMotifs`): E8 + tANS + DAG shared motif dictionary
    - Tier 3 (`plasticDeltas`): sparse active neuron deltas with lazy timestamps -/
structure FactoredBrain where
  proceduralGen : BitVec 64
  sharedMotifs  : List (List (BitVec 8))
  plasticDeltas : List PlasticNeuron
  decayShift    : Nat
  curTick       : Nat
  deriving DecidableEq, Repr

/-- A sparse event at a single tick: optional `(neuronId, injectedDelta)` plus
    an explicit tick advance. -/
abbrev SparseTickEvent := Option (Nat × BitVec 32)

/-- Apply a sparse update to a single neuron densely (decays EVERY neuron by 1
    tick on EVERY tick, then adds `delta` if `neuronId = targetId`). -/
def denseStepNeuron (s : Nat) (ev : SparseTickEvent) (nowTick : Nat)
    (n : PlasticNeuron) : PlasticNeuron :=
  let decayed := decayStep s n.value
  let updated :=
    match ev with
    | some (tid, d) => if n.neuronId == tid then decayed + d else decayed
    | none => decayed
  { n with value := updated, lastTick := nowTick }

/-- Apply a sparse update to a single neuron lazily: ONLY wakes and catches up
    `decayLazy s n.value (nowTick - n.lastTick)` when the neuron is actually
    targeted by `ev`; idle neurons are left untouched (`O(1)` idle work). -/
def lazyStepNeuron (s : Nat) (ev : SparseTickEvent) (nowTick : Nat)
    (n : PlasticNeuron) : PlasticNeuron :=
  match ev with
  | some (tid, d) =>
      if n.neuronId == tid then
        let caughtUp := decayLazy s n.value (nowTick - n.lastTick)
        { n with value := caughtUp + d, lastTick := nowTick }
      else
        n
  | none => n

/-- Materialize a single neuron at `nowTick` by flushing any pending lazy decay. -/
def materializeNeuron (s : Nat) (nowTick : Nat) (n : PlasticNeuron) : PlasticNeuron :=
  { n with value := decayLazy s n.value (nowTick - n.lastTick), lastTick := nowTick }

/-- Dense tick advance of an entire `FactoredBrain` (touches every neuron). -/
def denseAdvanceBrain (b : FactoredBrain) (ev : SparseTickEvent) : FactoredBrain :=
  let nextTick := b.curTick + 1
  { b with
    plasticDeltas := b.plasticDeltas.map (denseStepNeuron b.decayShift ev nextTick)
    curTick := nextTick }

/-- Lazy tick advance of an entire `FactoredBrain` (skips all idle neurons). -/
def lazyAdvanceBrain (b : FactoredBrain) (ev : SparseTickEvent) : FactoredBrain :=
  let nextTick := b.curTick + 1
  { b with
    plasticDeltas := b.plasticDeltas.map (lazyStepNeuron b.decayShift ev nextTick)
    curTick := nextTick }

/-- Run a sequence of sparse tick events densely. -/
def denseRunEvents (b : FactoredBrain) : List SparseTickEvent → FactoredBrain
  | [] => b
  | ev :: rest => denseRunEvents (denseAdvanceBrain b ev) rest

/-- Run a sequence of sparse tick events lazily. -/
def lazyRunEvents (b : FactoredBrain) : List SparseTickEvent → FactoredBrain
  | [] => b
  | ev :: rest => lazyRunEvents (lazyAdvanceBrain b ev) rest

/-- Materialize all lazy neurons in a `FactoredBrain` at `b.curTick`. -/
def materializeBrain (b : FactoredBrain) : FactoredBrain :=
  { b with plasticDeltas := b.plasticDeltas.map (materializeNeuron b.decayShift b.curTick) }

/-- Canonical little-endian byte encoding of a 32-bit word. -/
def flashU32LE (w : BitVec 32) : List UInt8 :=
  [ UInt8.ofNat (w.toNat % 256)
  , UInt8.ofNat ((w.toNat / 256) % 256)
  , UInt8.ofNat ((w.toNat / 65536) % 256)
  , UInt8.ofNat ((w.toNat / 16777216) % 256) ]

/-- Canonical little-endian byte encoding of a 64-bit word. -/
def flashU64LE (w : BitVec 64) : List UInt8 :=
  flashU32LE (BitVec.truncate 32 w) ++ flashU32LE (BitVec.truncate 32 (w >>> 32))

/-- Canonical little-endian byte serialization of a `PlasticNeuron` value. -/
def encodePlasticNeuron (n : PlasticNeuron) : List UInt8 :=
  flashU32LE (BitVec.ofNat 32 n.neuronId) ++ flashU32LE n.value

/-- Complete canonical byte serialization of a `FactoredBrain`, committing to
    ALL fields: Tier-1 `proceduralGen`, `decayShift`, `curTick`, Tier-2
    `sharedMotifs` (length-delimited), and materialized Tier-3 `plasticDeltas`. -/
def encodeFactoredBrain (b : FactoredBrain) : ByteArray :=
  let mat := materializeBrain b
  let seedBytes := flashU64LE mat.proceduralGen
  let metaBytes := flashU32LE (BitVec.ofNat 32 mat.decayShift) ++
                   flashU64LE (BitVec.ofNat 64 mat.curTick)
  let motifBytes := flashU32LE (BitVec.ofNat 32 mat.sharedMotifs.length) ++
    mat.sharedMotifs.flatMap (fun m =>
      flashU32LE (BitVec.ofNat 32 m.length) ++ m.map (fun x => UInt8.ofNat x.toNat))
  let deltaBytes := flashU32LE (BitVec.ofNat 32 mat.plasticDeltas.length) ++
    mat.plasticDeltas.flatMap encodePlasticNeuron
  ofBytesList (seedBytes ++ metaBytes ++ motifBytes ++ deltaBytes)

/-- Canonical `stateHash` of a `FactoredBrain`. -/
def factoredBrainHash (b : FactoredBrain) : BitVec 64 :=
  stateHashBytes (encodeFactoredBrain b)

/-- Invariant: every neuron timestamp is `≤ curTick`. -/
def brainTimestampsLe (b : FactoredBrain) : Prop :=
  ∀ n ∈ b.plasticDeltas, n.lastTick ≤ b.curTick

/-- Invariant: every neuron timestamp equals `curTick` (dense synchronized state). -/
def brainTimestampsEq (b : FactoredBrain) : Prop :=
  ∀ n ∈ b.plasticDeltas, n.lastTick = b.curTick

/-- Core single-neuron commuting lemma: materializing after a lazy step equals
    taking a dense step from the materialized neuron. -/
theorem materialize_lazyStepNeuron (s : Nat) (ev : SparseTickEvent) (t : Nat)
    (n : PlasticNeuron) (hle : n.lastTick ≤ t) :
    materializeNeuron s (t + 1) (lazyStepNeuron s ev (t + 1) n) =
      denseStepNeuron s ev (t + 1) (materializeNeuron s t n) := by
  have hsub : t + 1 - n.lastTick = (t - n.lastTick) + 1 := by omega
  cases ev with
  | none =>
      simp only [lazyStepNeuron, materializeNeuron, denseStepNeuron, hsub, decayLazy_succ]
  | some p =>
      rcases p with ⟨tid, d⟩
      by_cases hmatch : (n.neuronId == tid) = true
      · simp only [lazyStepNeuron, hmatch, ↓reduceIte, materializeNeuron, denseStepNeuron,
          Nat.sub_self, decayLazy_zero, hsub, decayLazy_succ]
      · have hf : (n.neuronId == tid) = false := by
          cases h : (n.neuronId == tid) <;> simp_all
        simp only [lazyStepNeuron, hf, Bool.false_eq_true, ↓reduceIte,
          materializeNeuron, denseStepNeuron, hsub, decayLazy_succ]

theorem lazyStepNeuron_lastTick_le (s : Nat) (ev : SparseTickEvent) (t : Nat)
    (n : PlasticNeuron) (hle : n.lastTick ≤ t) :
    (lazyStepNeuron s ev (t + 1) n).lastTick ≤ t + 1 := by
  cases ev with
  | none => simp only [lazyStepNeuron]; omega
  | some p =>
      rcases p with ⟨tid, d⟩
      by_cases hmatch : (n.neuronId == tid) = true
      · simp only [lazyStepNeuron, hmatch, ↓reduceIte]; omega
      · have hf : (n.neuronId == tid) = false := by
          cases h : (n.neuronId == tid) <;> simp_all
        simp only [lazyStepNeuron, hf, Bool.false_eq_true, ↓reduceIte]; omega

/-- Single-tick brain commuting lemma. -/
theorem materialize_lazyAdvanceBrain (b : FactoredBrain) (ev : SparseTickEvent)
    (hle : brainTimestampsLe b) :
    materializeBrain (lazyAdvanceBrain b ev) =
      denseAdvanceBrain (materializeBrain b) ev := by
  unfold materializeBrain lazyAdvanceBrain denseAdvanceBrain
  simp only [List.map_map]
  congr 1
  apply List.map_congr_left
  intro n hn
  exact materialize_lazyStepNeuron b.decayShift ev b.curTick n (hle n hn)

theorem lazyAdvanceBrain_timestampsLe (b : FactoredBrain) (ev : SparseTickEvent)
    (hle : brainTimestampsLe b) :
    brainTimestampsLe (lazyAdvanceBrain b ev) := by
  intro n hn
  unfold lazyAdvanceBrain at hn
  simp only [List.mem_map] at hn
  rcases hn with ⟨m, hm, rfl⟩
  exact lazyStepNeuron_lastTick_le b.decayShift ev b.curTick m (hle m hm)

/-- Multi-tick brain commuting lemma: materializing after running ANY sequence
    of sparse events lazily equals running those events densely from the
    materialized starting brain. -/
theorem materialize_lazyRunEvents (b : FactoredBrain) (evs : List SparseTickEvent)
    (hle : brainTimestampsLe b) :
    materializeBrain (lazyRunEvents b evs) =
      denseRunEvents (materializeBrain b) evs := by
  induction evs generalizing b with
  | nil => rfl
  | cons ev rest ih =>
      simp only [lazyRunEvents, denseRunEvents]
      have hle' := lazyAdvanceBrain_timestampsLe b ev hle
      rw [ih (lazyAdvanceBrain b ev) hle']
      rw [materialize_lazyAdvanceBrain b ev hle]

/-- **Phase 21 Theorem 1 (`lazy_decay_equiv_dense`)**:
    Updating idle neurons lazily on wake via `decayLazy (v, nowTick - lastTick)`
    produces the EXACT same materialized `FactoredBrain`, full canonical
    serialized bytes, and `stateHashBytes` as dense per-tick decay over any
    event sequence. -/
theorem lazy_decay_equiv_dense (b : FactoredBrain) (evs : List SparseTickEvent)
    (hinit : brainTimestampsEq b) :
    materializeBrain (lazyRunEvents b evs) = denseRunEvents b evs ∧
    encodeFactoredBrain (lazyRunEvents b evs) = encodeFactoredBrain (denseRunEvents b evs) ∧
    factoredBrainHash (lazyRunEvents b evs) = factoredBrainHash (denseRunEvents b evs) := by
  have hle : brainTimestampsLe b := fun n hn => Nat.le_of_eq (hinit n hn)
  have hmat_of_eq : ∀ x : FactoredBrain, brainTimestampsEq x → materializeBrain x = x := by
    intro x hx
    unfold materializeBrain
    cases x with
    | mk pg sm pd ds ct =>
        simp only [FactoredBrain.mk.injEq, true_and]
        have hcongr : pd.map (materializeNeuron ds ct) = pd.map id := by
          apply List.map_congr_left
          intro n hn
          have heq : n.lastTick = ct := hx n hn
          cases n with
          | mk nid val lt =>
              dsimp only at heq
              subst heq
              simp only [materializeNeuron, id_eq, Nat.sub_self, decayLazy_zero]
        rw [hcongr, List.map_id]
        exact ⟨rfl, trivial⟩
  have hmat0 : materializeBrain b = b := hmat_of_eq b hinit
  have hmain : materializeBrain (lazyRunEvents b evs) = denseRunEvents b evs := by
    rw [materialize_lazyRunEvents b evs hle, hmat0]
  have hdense_mat : materializeBrain (denseRunEvents b evs) = denseRunEvents b evs := by
    suffices hgen : ∀ (x : FactoredBrain) (xs : List SparseTickEvent),
        brainTimestampsEq x → materializeBrain (denseRunEvents x xs) = denseRunEvents x xs by
      exact hgen b evs hinit
    intro x xs hx
    induction xs generalizing x with
    | nil => exact hmat_of_eq x hx
    | cons e rs ih =>
        simp only [denseRunEvents]
        apply ih
        intro n hn
        unfold denseAdvanceBrain at hn
        simp only [List.mem_map] at hn
        rcases hn with ⟨m, _, rfl⟩
        rfl
  have henc : encodeFactoredBrain (lazyRunEvents b evs) = encodeFactoredBrain (denseRunEvents b evs) := by
    unfold encodeFactoredBrain
    rw [hmain, hdense_mat]
  exact ⟨hmain, henc, congrArg stateHashBytes henc⟩

/-! ## 2. `FlashSlab`, Bounded RAM LRU, & Deterministic `T + max 1 K` Tick-Delay Contract -/

/-- Row-column-bundled cold weight block stored on NVMe or browser OPFS
    (size strictly in `[65536, 262144]` bytes, i.e. 64 KB to 256 KB). -/
structure FlashSlab where
  slabId      : Nat
  rowCount    : Nat
  colCount    : Nat
  slabBytes   : Nat
  payloadWord : BitVec 32
  deriving DecidableEq, Repr

/-- Valid FlashSlab size constraint (64 KB to 256 KB, Alizadeh et al. 2024). -/
def flashSlabSizeValid (s : FlashSlab) : Bool :=
  decide (65536 ≤ s.slabBytes ∧ s.slabBytes ≤ 262144)

/-- Bounded RAM LRU cache storing at most `maxSlabs` resident `FlashSlab` entries. -/
structure FlashCache where
  maxSlabs : Nat
  entries  : List FlashSlab
  deriving DecidableEq, Repr

/-- Insert a slab into the bounded LRU cache, evicting oldest entries past `maxSlabs`. -/
def flashCacheInsert (c : FlashCache) (s : FlashSlab) : FlashCache :=
  let dedup := c.entries.filter (fun e => e.slabId != s.slabId)
  { c with entries := (s :: dedup).take c.maxSlabs }

theorem flashCacheInsert_bounded (c : FlashCache) (s : FlashSlab) :
    (flashCacheInsert c s).entries.length ≤ c.maxSlabs := by
  simp only [flashCacheInsert, List.length_take]
  exact Nat.min_le_left _ _

/-- An in-flight asynchronous NVMe/OPFS fetch issued at `reqTick` under the
    deterministic tick-delay contract `effK := max 1 contractK`: the slab
    payload becomes visible at EXACT tick `reqTick + effK` regardless of
    physical arrival latency `physLatency`. -/
structure InflightFetch where
  slab        : FlashSlab
  reqTick     : Nat
  readyTick   : Nat
  physLatency : Nat
  deriving DecidableEq, Repr

/-- Deterministic state machine for Flash offloading with contract delay
    `effK = max 1 contractK` (matching `crates/wrela-flash` `contract_k.max(1)`). -/
structure FlashDelayState where
  curTick     : Nat
  contractK   : Nat
  accumHash   : BitVec 64
  cache       : FlashCache
  inflight    : List InflightFetch
  deriving DecidableEq, Repr

/-- Mix a slab's deterministic payload word into the running 64-bit state hash
    using the exact FNV-1a64 step (pure integer `BitVec 64`). -/
def mixSlabWord (h : BitVec 64) (w : BitVec 32) : BitVec 64 :=
  (h ^^^ (BitVec.zeroExtend 64 w)) * 0x00000100000001b3#64

/-- Step the deterministic Flash offloading engine by one tick.
    Uses `effK := max 1 st.contractK` so even `contractK = 0` delivers cleanly
    on `curTick + 1`, matching `crates/wrela-flash` identically. -/
def flashDelayStep (latFn : Nat → Nat) (st : FlashDelayState)
    (reqSlab : Option FlashSlab) : FlashDelayState :=
  let nextTick := st.curTick + 1
  let effK := max 1 st.contractK
  let withReq : List InflightFetch :=
    match reqSlab with
    | some sl =>
        st.inflight ++ [{ slab := sl
                        , reqTick := st.curTick
                        , readyTick := st.curTick + effK
                        , physLatency := latFn st.curTick }]
    | none => st.inflight
  let ready := withReq.filter (fun f => f.readyTick == nextTick)
  let stillPending := withReq.filter (fun f => !(f.readyTick == nextTick))
  let cache' := ready.foldl (fun c f => flashCacheInsert c f.slab) st.cache
  let hash' := ready.foldl (fun h f => mixSlabWord h f.slab.payloadWord) st.accumHash
  { st with
    curTick := nextTick
    accumHash := hash'
    cache := cache'
    inflight := stillPending }

/-- Run a sequence of optional cold-slab requests under physical latency schedule `latFn`. -/
def flashDelayRun (latFn : Nat → Nat) (st : FlashDelayState) :
    List (Option FlashSlab) → FlashDelayState
  | [] => st
  | req :: rest => flashDelayRun latFn (flashDelayStep latFn st req) rest

/-- Logical projection of an `InflightFetch` erasing physical disk latency. -/
def eraseLatency (f : InflightFetch) : Nat × Nat × FlashSlab :=
  (f.reqTick, f.readyTick, f.slab)

/-- Equivalence of two `FlashDelayState`s up to physical I/O latency metadata. -/
def flashStateEquiv (a b : FlashDelayState) : Prop :=
  a.curTick = b.curTick ∧
  a.contractK = b.contractK ∧
  a.accumHash = b.accumHash ∧
  a.cache = b.cache ∧
  a.inflight.map eraseLatency = b.inflight.map eraseLatency

private theorem filter_map_eraseLatency (xs ys : List InflightFetch)
    (h : xs.map eraseLatency = ys.map eraseLatency) (p : Nat → Bool) :
    (xs.filter (fun f => p f.readyTick)).map eraseLatency =
      (ys.filter (fun f => p f.readyTick)).map eraseLatency := by
  induction xs generalizing ys with
  | nil =>
      cases ys with
      | nil => rfl
      | cons _ _ => simp at h
  | cons x xt ih =>
      cases ys with
      | nil => simp at h
      | cons y yt =>
          simp only [List.map_cons, List.cons.injEq] at h
          have hrt : x.readyTick = y.readyTick := by
            have := congrArg (fun t => t.2.1) h.1
            simpa [eraseLatency] using this
          cases hpy : p y.readyTick with
          | true =>
              simp only [List.filter_cons, hrt, hpy, ↓reduceIte, List.map_cons, h.1]
              exact congrArg (eraseLatency y :: ·) (ih yt h.2)
          | false =>
              simp only [List.filter_cons, hrt, hpy, Bool.false_eq_true, ↓reduceIte]
              exact ih yt h.2

private theorem foldl_cache_eq_of_eraseLatency (xs ys : List InflightFetch)
    (h : xs.map eraseLatency = ys.map eraseLatency) (c : FlashCache) :
    xs.foldl (fun acc f => flashCacheInsert acc f.slab) c =
      ys.foldl (fun acc f => flashCacheInsert acc f.slab) c := by
  induction xs generalizing ys c with
  | nil =>
      cases ys with
      | nil => rfl
      | cons _ _ => simp at h
  | cons x xt ih =>
      cases ys with
      | nil => simp at h
      | cons y yt =>
          simp only [List.map_cons, List.cons.injEq] at h
          have hsl : x.slab = y.slab := by
            have := congrArg (fun t => t.2.2) h.1
            simpa [eraseLatency] using this
          simp only [List.foldl_cons, hsl]
          exact ih yt h.2 (flashCacheInsert c y.slab)

private theorem foldl_hash_eq_of_eraseLatency (xs ys : List InflightFetch)
    (h : xs.map eraseLatency = ys.map eraseLatency) (acc : BitVec 64) :
    xs.foldl (fun a f => mixSlabWord a f.slab.payloadWord) acc =
      ys.foldl (fun a f => mixSlabWord a f.slab.payloadWord) acc := by
  induction xs generalizing ys acc with
  | nil =>
      cases ys with
      | nil => rfl
      | cons _ _ => simp at h
  | cons x xt ih =>
      cases ys with
      | nil => simp at h
      | cons y yt =>
          simp only [List.map_cons, List.cons.injEq] at h
          have hsl : x.slab = y.slab := by
            have := congrArg (fun t => t.2.2) h.1
            simpa [eraseLatency] using this
          simp only [List.foldl_cons, hsl]
          exact ih yt h.2 (mixSlabWord acc y.slab.payloadWord)

theorem flashDelayStep_equiv (lat1 lat2 : Nat → Nat) (a b : FlashDelayState)
    (req : Option FlashSlab) (heq : flashStateEquiv a b) :
    flashStateEquiv (flashDelayStep lat1 a req) (flashDelayStep lat2 b req) := by
  rcases heq with ⟨ht, hk, hh, hc, hinf⟩
  unfold flashDelayStep
  let effKA := max 1 a.contractK
  let effKB := max 1 b.contractK
  let withReqA : List InflightFetch :=
    match req with
    | some sl => a.inflight ++ [{ slab := sl, reqTick := a.curTick, readyTick := a.curTick + effKA, physLatency := lat1 a.curTick }]
    | none => a.inflight
  let withReqB : List InflightFetch :=
    match req with
    | some sl => b.inflight ++ [{ slab := sl, reqTick := b.curTick, readyTick := b.curTick + effKB, physLatency := lat2 b.curTick }]
    | none => b.inflight
  have hwith : withReqA.map eraseLatency = withReqB.map eraseLatency := by
    cases req with
    | none => exact hinf
    | some sl =>
        dsimp only [withReqA, withReqB, effKA, effKB]
        simp only [List.map_append, List.map_cons, List.map_nil, eraseLatency, hinf, ht, hk]
  have hready := filter_map_eraseLatency withReqA withReqB hwith (fun r => r == b.curTick + 1)
  have hpend := filter_map_eraseLatency withReqA withReqB hwith (fun r => !(r == b.curTick + 1))
  have hcache := foldl_cache_eq_of_eraseLatency _ _ hready b.cache
  have hhash := foldl_hash_eq_of_eraseLatency _ _ hready b.accumHash
  refine ⟨by rw [ht], hk, ?_, ?_, ?_⟩
  · change (withReqA.filter (fun f => f.readyTick == a.curTick + 1)).foldl
        (fun h f => mixSlabWord h f.slab.payloadWord) a.accumHash =
      (withReqB.filter (fun f => f.readyTick == b.curTick + 1)).foldl
        (fun h f => mixSlabWord h f.slab.payloadWord) b.accumHash
    rw [ht, hh]; exact hhash
  · change (withReqA.filter (fun f => f.readyTick == a.curTick + 1)).foldl
        (fun c f => flashCacheInsert c f.slab) a.cache =
      (withReqB.filter (fun f => f.readyTick == b.curTick + 1)).foldl
        (fun c f => flashCacheInsert c f.slab) b.cache
    rw [ht, hc]; exact hcache
  · change (withReqA.filter (fun f => !(f.readyTick == a.curTick + 1))).map eraseLatency =
      (withReqB.filter (fun f => !(f.readyTick == b.curTick + 1))).map eraseLatency
    rw [ht]; exact hpend

/-- **Phase 21 Theorem 2 (`flash_delay_contract_deterministic`)**:
    For ANY two physical disk/OPFS latency schedules `lat1` and `lat2`, running
    any sequence of cold-slab requests under the `T + max 1 K` tick-delay contract
    produces bit-identical `accumHash`, bit-identical RAM `FlashCache` contents,
    and bit-identical serialized state hash `stateHashBytes`. -/
theorem flash_delay_contract_deterministic (lat1 lat2 : Nat → Nat)
    (st : FlashDelayState) (reqs : List (Option FlashSlab)) :
    (flashDelayRun lat1 st reqs).accumHash = (flashDelayRun lat2 st reqs).accumHash ∧
    (flashDelayRun lat1 st reqs).cache = (flashDelayRun lat2 st reqs).cache ∧
    stateHashBytes (ofBytesList (flashU64LE (flashDelayRun lat1 st reqs).accumHash)) =
      stateHashBytes (ofBytesList (flashU64LE (flashDelayRun lat2 st reqs).accumHash)) := by
  suffices hgen : ∀ (a b : FlashDelayState) (rs : List (Option FlashSlab)),
      flashStateEquiv a b → flashStateEquiv (flashDelayRun lat1 a rs) (flashDelayRun lat2 b rs) by
    have hrefl : flashStateEquiv st st := ⟨rfl, rfl, rfl, rfl, rfl⟩
    have hfin := hgen st st reqs hrefl
    exact ⟨hfin.2.2.1, hfin.2.2.2.1, by rw [hfin.2.2.1]⟩
  intro a b rs hab
  induction rs generalizing a b with
  | nil => exact hab
  | cons r rest ih =>
      exact ih _ _ (flashDelayStep_equiv lat1 lat2 a b r hab)

/-! ## 3. Certified Zero-SSD `HoloTree` `defectMask` Bypass (`DefectM 0`) -/

/-- RAM-resident `HoloTree` summary header for a cold `FlashSlab`. -/
structure HoloDefectEntry where
  slabId       : Nat
  defectMask   : BitVec 32
  envelopeWord : BitVec 32
  coldWord     : BitVec 32
  deriving DecidableEq, Repr

/-- Soundness predicate for a `HoloTree` Bloom/syndrome defect entry:
    whenever `defectMask = 0`, the RAM-resident envelope matches the cold slab. -/
def holoDefectValid (e : HoloDefectEntry) : Prop :=
  e.defectMask = 0#32 → e.envelopeWord = e.coldWord

/-- Construct a `HoloDefectEntry` whose syndrome `defectMask` is computed
    directly as `envelopeWord ^^^ coldWord`, certifying `holoDefectValid` by
    construction (matching `HoloDefectIndex::register_verified` in Rust). -/
def mkVerifiedHoloDefectEntry (slabId : Nat) (envelopeWord coldWord : BitVec 32) :
    HoloDefectEntry :=
  { slabId := slabId
    defectMask := envelopeWord ^^^ coldWord
    envelopeWord := envelopeWord
    coldWord := coldWord }

theorem mkVerifiedHoloDefectEntry_valid (slabId : Nat) (env cold : BitVec 32) :
    holoDefectValid (mkVerifiedHoloDefectEntry slabId env cold) := by
  intro h
  simp only [mkVerifiedHoloDefectEntry] at h
  exact BitVec.xor_eq_zero_iff.mp h

/-- Construct a `DefectM 0` morphism from a `HoloTree` defect index:
    - `fast`: O(1) RAM-resident envelope read (zero SSD/OPFS I/O)
    - `delta`: `e.defectMask`
    - `exact`: unconditional cold SSD/OPFS slab read (`e.coldWord`) -/
def holoFlashBypassDefect : DefectM HoloDefectEntry (BitVec 32) 0 where
  fast  := fun e => e.envelopeWord
  delta := fun e => e.defectMask
  exact := fun e => e.coldWord
  dist  := discreteDist

/-- **Phase 21 Theorem 3 (`zero_ssd_defect_bypass_sound`)**:
    Whenever a RAM-resident `HoloTree` entry satisfies `holoDefectValid e`
    (guaranteed for any `mkVerifiedHoloDefectEntry`), skipping cold SSD/OPFS I/O
    on `e.defectMask = 0` via `holoFlashBypassDefect.run` produces the EXACT same
    32-bit result word AND bit-identical `mixSlabWord` `stateHash` update as
    unconditionally reading the cold slab from SSD/OPFS. -/
theorem zero_ssd_defect_bypass_sound (e : HoloDefectEntry) (prevHash : BitVec 64)
    (hvalid : holoDefectValid e) :
    holoFlashBypassDefect.run e = e.coldWord ∧
    mixSlabWord prevHash (holoFlashBypassDefect.run e) = mixSlabWord prevHash e.coldWord := by
  unfold DefectM.run holoFlashBypassDefect
  by_cases h0 : (e.defectMask == 0#32) = true
  · have heq0 : e.defectMask = 0#32 := beq_iff_eq.mp h0
    simp only [h0, ↓reduceIte, hvalid heq0, and_self]
  · simp only [h0, Bool.false_eq_true, ↓reduceIte, and_self]

end WrelaSpec
