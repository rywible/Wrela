/- Host pacing and replay. Hardware coordinates are never read by a
   closed transition. The pace checker works on exact count differences. -/
import WrelaVerify.ClockCredit
import WrelaVerify.EndToEndV2

namespace WrelaVerify.TimeBridge
open WrelaCore WrelaLang

inductive ClockMode where
  | realtime
  | burst
  | pausedResume
  deriving Repr, DecidableEq, BEq, Inhabited

structure TimeFrame where
  hwTick : UInt64
  humanDtUs : UInt32
  gammaQ16 : UInt32
  gammaDotQ16 : Int32
  mode : ClockMode
  pauseGapUs : UInt64
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Frequency in counts per second is hzNum / hzDen. Calibration compares
    an independent reference interval to its observed raw count difference. -/
structure Law where
  origin : Nat
  hzNum : Nat
  hzDen : Nat
  sampleCounts : Nat
  sampleUs : Nat
  errorUs : Nat
  jitterUs : Nat
  maxAccel : Nat
  scale : Nat
  entryCredit : Credit
  deriving Repr, DecidableEq

def distance (x y : Nat) := (x-y)+(y-x)
def Law.raw (l : Law) (counts : Nat) := counts * 1000000 * l.hzDen

def Law.calibrated (l : Law) : Bool :=
  decide (0 < l.hzNum ∧ l.hzNum < 2^64 ∧ 0 < l.hzDen ∧ l.hzDen < 2^64 ∧
    l.origin < 2^64 ∧ 0 < l.sampleCounts ∧ l.sampleCounts < 2^64 ∧
    l.errorUs < l.sampleUs ∧ l.sampleUs < 2^64 ∧
    distance (l.raw l.sampleCounts) (l.sampleUs*l.hzNum) ≤ l.errorUs*l.hzNum ∧
    l.jitterUs < 2^64 ∧ l.maxAccel < 2^32 ∧ (C+1)*l.scale ≤ 2^128 ∧
    covers l.scale l.entryCredit = true)

structure Cursor where
  last : Nat
  gaps : Nat
  ticks : Nat
  deadline : Nat
  rate : Nat
  first : Bool
  deriving Repr, DecidableEq, BEq

def initial (l : Law) (g : Nat) : Cursor :=
  ⟨l.origin,0,0,units l.scale l.entryCredit,g,true⟩

def valid (l : Law) (s : Cursor) : Prop :=
  l.origin+s.gaps ≤ s.last ∧ s.last < 2^64 ∧ s.ticks < 2^64 ∧
    units l.scale l.entryCredit ≤ s.deadline ∧ s.deadline < 2^128 ∧
    allowed l.scale s.rate = true

instance (l : Law) (s : Cursor) : Decidable (valid l s) := by unfold valid; infer_instance

def derivative (s : Cursor) (next : Nat) : Int :=
  if s.first then 0 else ((next:Int)-s.rate)*1000000*s.rate

def requested (l : Law) (s : Cursor) (g : Nat) :=
  s.deadline % l.scale + increment l.scale g

def advance (l : Law) (s : Cursor) (f : TimeFrame) : Cursor :=
  ⟨f.hwTick.toNat, s.gaps, s.ticks+1,
    s.deadline+increment l.scale f.gammaQ16.toNat, f.gammaQ16.toNat, false⟩

def actual (l : Law) (s : Cursor) := l.raw (s.last-l.origin-s.gaps)*l.scale
def target (l : Law) (s : Cursor) := (s.deadline-units l.scale l.entryCredit)*l.hzNum
def budget (l : Law) := l.jitterUs*l.hzNum*l.scale

/-- Compare the original rational readings. An error of exactly the
    permitted tolerance is on time. Preserve early completions as well. -/
def slipDefect (l : Law) (s : Cursor) : Bool :=
  decide (target l s + budget l < actual l s) ||
  decide (actual l s + budget l < target l s)

theorem realtime_slip_detected (l : Law) (s : Cursor) :
    slipDefect l s = true ↔ budget l < distance (actual l s) (target l s) := by
  simp only [slipDefect, Bool.or_eq_true, decide_eq_true_eq, distance]
  omega

structure ClockMapCert where
  frame : TimeFrame
  next : Cursor
  missed : Bool
  deriving Repr, DecidableEq

def modeOK (f : TimeFrame) : Bool :=
  match f.mode with
  | .pausedResume => false
  | .realtime => f.gammaQ16.toNat == one
  | .burst => true

def accepts (l : Law) (s : Cursor) (cert : ClockMapCert) : Bool :=
  let f := cert.frame
  let v := derivative s f.gammaQ16.toNat
  let post := advance l s f
  decide (l.calibrated = true ∧ valid l s ∧ s.last ≤ f.hwTick.toNat ∧
    modeOK f = true ∧ f.pauseGapUs.toNat = 0 ∧
    (s.first = true → s.rate = f.gammaQ16.toNat) ∧
    v.natAbs ≤ l.maxAccel*C ∧ f.gammaDotQ16.toInt = v / (C:Int) ∧
    f.humanDtUs.toNat = requested l s f.gammaQ16.toNat / l.scale ∧
    cert.next = post ∧ cert.missed = slipDefect l post ∧ valid l post)

theorem Law.bounds (l : Law) (h : l.calibrated) :
    0 < l.scale ∧ (C+1)*l.scale ≤ 2^128 ∧
    distance (l.raw l.sampleCounts) (l.sampleUs*l.hzNum) ≤ l.errorUs*l.hzNum := by
  simp only [Law.calibrated, decide_eq_true_eq, covers, Bool.and_eq_true] at h
  exact ⟨h.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2, h.2.2.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.1⟩


/-- Check every committed boundary against the independent conservation
    equation, rather than comparing two spellings of the same recurrence. -/
theorem clockMapCert_sound {l : Law} {s : Cursor} {cert : ClockMapCert}
    (h : accepts l s cert) :
    let f := cert.frame
    let v := derivative s f.gammaQ16.toNat
    let g := f.gammaQ16.toNat
    let d := f.humanDtUs.toNat
    let r := cert.next
    (distance (l.raw l.sampleCounts) (l.sampleUs*l.hzNum) ≤ l.errorUs*l.hzNum) ∧
    valid l r ∧ s.last ≤ r.last ∧ r.ticks = s.ticks+1 ∧ r.gaps = s.gaps ∧
    r.rate = g ∧ 0 < g ∧ f.mode ≠ .pausedResume ∧ f.pauseGapUs.toNat = 0 ∧
    (s.first = true → f.gammaDotQ16.toInt = 0 ∧ s.rate = g) ∧
    v.natAbs ≤ l.maxAccel*C ∧
    f.gammaDotQ16.toInt * (C:Int) ≤ v ∧ v < (f.gammaDotQ16.toInt+1) * (C:Int) ∧
    d ≤ C ∧ requested l s g < 2^128 ∧ r.deadline % l.scale < l.scale ∧
    (d*l.scale + r.deadline%l.scale)*g = s.deadline%l.scale*g+C*l.scale ∧
    r.deadline = s.deadline+increment l.scale g ∧
    (cert.missed = true ↔ budget l < distance (actual l r) (target l r)) := by
  simp only [accepts,decide_eq_true_eq] at h
  obtain ⟨cfg,_,mono,mode,gap,first,slope,dot,dt,out,flag,bound⟩ := h
  obtain ⟨pos,wide,sample⟩ := l.bounds cfg
  have rate : allowed l.scale cert.frame.gammaQ16.toNat := bound.2.2.2.2.2
  have hp := rate
  simp only [allowed,Bool.and_eq_true,decide_eq_true_eq] at hp
  have narrow := tick_width cert.frame.gammaQ16.toNat (Nat.mod_lt s.deadline pos) wide
  have cp : (0:Int) < C := by decide
  dsimp only
  rw [out,flag,dt]
  refine ⟨sample,bound,mono,rfl,rfl,rfl,hp.1.1,?_,gap,?_,slope,?_,?_,narrow.2.1,narrow.1,
    Nat.mod_lt _ pos,?_,rfl,realtime_slip_detected _ _⟩
  · intro bad
    simp [modeOK,bad] at mode
  · intro start
    exact ⟨by simp [dot,derivative,start],first start⟩
  · rw [dot]
    exact Int.ediv_mul_le _ (by omega)
  · rw [dot]
    exact Int.lt_ediv_add_one_mul_self _ cp
  · dsimp only [advance,requested]
    rw [← Nat.mod_add_mod s.deadline l.scale (increment _ _)]
    exact exact_palette_tick rate

def resume (l : Law) (s : Cursor) (start : UInt64) (f : TimeFrame) : Option Cursor :=
  if f.mode == .pausedResume && s.last ≤ start.toNat && start.toNat ≤ f.hwTick.toNat &&
    f.humanDtUs.toNat == 0 && f.gammaQ16.toNat == s.rate && f.gammaDotQ16.toInt == 0 &&
    f.pauseGapUs.toNat == l.raw (f.hwTick.toNat-start.toNat) / l.hzNum then
    some {s with last:=f.hwTick.toNat,gaps:=s.gaps+(f.hwTick.toNat-start.toNat)}
  else none

theorem resume_exact {l : Law} {s r : Cursor} {start : UInt64} {f : TimeFrame}
    (before : valid l s) (ok : resume l s start f = some r) :
    valid l r ∧ r.ticks = s.ticks ∧ r.deadline = s.deadline ∧ r.rate = s.rate ∧
    r.first = s.first ∧ r.last-s.last = (start.toNat-s.last)+(r.gaps-s.gaps) ∧
    r.last-r.gaps = start.toNat-s.gaps := by
  unfold resume at ok
  split at ok <;> try contradiction
  rename_i h
  simp only [Bool.and_eq_true,decide_eq_true_eq] at h
  cases ok
  have hi := f.hwTick.toNat_lt
  simp only [valid] at before ⊢
  refine ⟨⟨?_,hi,before.2.2⟩,trivial,trivial,trivial,trivial,?_,?_⟩ <;> omega



/-- A discontinuous manual selection starts a derivative segment. Only
    the selected rate and the host marker change. -/
def selectRate (l : Law) (s : Cursor) (atCount : UInt64) (g : UInt32) : Option Cursor :=
  if s.last ≤ atCount.toNat && allowed l.scale g.toNat then
    some {s with first:=true,rate:=g.toNat,last:=atCount.toNat}
  else none

inductive Event where
  | step (proof : ClockMapCert) (wire : ByteArray)
  | gap (start : UInt64) (frame : TimeFrame)
  | select (count : UInt64) (rate : UInt32)

def Event.wire? : Event → Option ByteArray
  | .step _ a => some a
  | _ => none

def tape (xs : List Event) := xs.filterMap Event.wire?

def Event.pace (l : Law) (s : Cursor) : Event → Option Cursor
  | .step cert _ => if accepts l s cert then some cert.next else none
  | .gap start f => resume l s start f
  | .select h g => selectRate l s h g

/-- The cursor is host audit state. A control neither calls the world
    nor contributes a memory to the commit trace. Wire bytes include
    the complete authorized input segment at this physical tick. -/
def play (step : Mem → Mem) (l : Law) (s : Cursor) (m : Mem) :
    List Event → Option (List Mem × Cursor)
  | [] => some ([],s)
  | e :: xs => do
    let r ← e.pace l s
    match e.wire? with
    | none => play step l r m xs
    | some b =>
      let next := step {m with input:=b}
      let (ms,last) ← play step l r next xs
      return (next::ms,last)

theorem projected {step : Mem → Mem} {l : Law} {s last : Cursor} {m : Mem}
    {xs : List Event} {ms : List Mem} (accepted : play step l s m xs = some (ms,last)) :
    ms = commitTrace step m (tape xs) := by
  induction xs generalizing s m ms with
  | nil => simp [play] at accepted; exact accepted.1
  | cons e xs ih =>
    cases h : e.pace l s with
    | none => simp [play,h] at accepted
    | some r =>
      cases w : e.wire? with
      | none =>
        simp [play,h,w] at accepted
        simpa [tape,w] using ih accepted
      | some b =>
        let next := step {m with input:=b}
        cases rest : play step l r next xs with
        | none =>
          change play step l r (step {m with input:=b}) xs = _ at rest
          simp [play,h,w,rest] at accepted
        | some result =>
          obtain ⟨tail,c⟩ := result
          change play step l r (step {m with input:=b}) xs = _ at rest
          simp [play,h,w,rest] at accepted
          obtain ⟨rfl,rfl⟩ := accepted
          simp [tape,w,commitTrace,ih rest]



/-- Any two verified host schedules for a fixed typed program agree at
    *every* commit. No closed-world device or mode field enters the input. -/
theorem proper_time_reparam_invariant
    (p : TypedDeclProg) (layout : SoaLayout) (m : Mem)
    {l l' : Law} {s s' r r' : Cursor} {a b : List Event} {x y : List Mem}
    (same : tape a = tape b)
    (left : play (fun z => (evalDeclStep p layout z).1) l s m a = some (x,r))
    (right : play (fun z => (evalDeclStep p layout z).1) l' s' m b = some (y,r')) :
    x = y := by
  rw [projected left, projected right, same]

/-- A visible timing packet is part of the recorded input segment. This
    conclusion includes replay through the decoded Wasm fragment when
    the original fragment and layout checks succeed. -/
theorem interactive_replay_deterministic
    (c : CompiledCartridge) (m : Mem)
    {l l' : Law} {s s' r r' : Cursor} {a b : List Event} {x y : List Mem}
    (same : tape a = tape b)
    (left : play (fun z => (evalDeclStep c.typedProg c.layout z).1) l s m a = some (x,r))
    (right : play (fun z => (evalDeclStep c.typedProg c.layout z).1) l' s' m b = some (y,r')) :
    x = y ∧ (c.supported = true → Mem.WFLayout c.parProg.layout.memLayout m →
      (∀ frame ∈ tape b, (byteList frame).length = c.parProg.layout.memLayout.inputBytes) →
      (WrelaBackends.decodeAuditWasmV2 c.wasmBytes).map (fun wasm =>
        commitTrace (fun z => WrelaBackends.evalWasmV2Step wasm c.parProg.layout.memLayout z
          ((tickLens.read z).map BitVec.toNat |>.getD 0)) m (tape b)) = some x) := by
  refine ⟨proper_time_reparam_invariant _ _ _ same left right, ?_⟩
  intro supported wf sizes
  rw [projected left,same]
  exact decodedWasm_commitTrace c supported _ sizes m wf

/-- The resuming control modifies only the host cursor. The continuation
    receives the very same canonical memory, including pending queues. -/
theorem pause_zero_tick_invariant (step : Mem → Mem) (m : Mem) (xs : List Event)
    {l : Law} {s r : Cursor} {start : UInt64} {f : TimeFrame}
    (before : valid l s) (pause : resume l s start f = some r) :
    play step l s m (.gap start f :: xs) = play step l r m xs ∧
    play step l s m [.gap start f] = some ([],r) ∧
    r.ticks = s.ticks ∧ r.deadline % l.scale = s.deadline % l.scale ∧ r.rate = s.rate := by
  have eq := resume_exact before pause
  simp [play,Event.pace,Event.wire?,pause,eq.2.1,eq.2.2.1,eq.2.2.2.1]

theorem controls_preserve_cursor {l : Law} {s r : Cursor} {e : Event}
    (before : valid l s) (ok : e.pace l s = some r) :
    valid l r ∧ r.ticks = s.ticks + (if e.wire?.isSome then 1 else 0) := by
  cases e with
  | step cert _ =>
    cases passed : accepts l s cert with
    | false => simp [Event.pace,passed] at ok
    | true =>
      simp [Event.pace,passed] at ok
      subst r
      have h := clockMapCert_sound passed
      exact ⟨h.2.1,h.2.2.2.1⟩
  | gap start f =>
    have h := resume_exact before (show resume l s start f = some r from ok)
    exact ⟨h.1,h.2.1⟩
  | select n g =>
    simp only [Event.pace,selectRate] at ok
    split at ok <;> try contradiction
    rename_i h
    simp only [Bool.and_eq_true,decide_eq_true_eq] at h
    cases ok
    exact ⟨⟨Nat.le_trans before.1 h.1,n.toNat_lt,before.2.2.1,before.2.2.2.1,
      before.2.2.2.2.1,h.2⟩,rfl⟩



theorem counted {step : Mem → Mem} {l : Law} {s last : Cursor} {m : Mem}
    {xs : List Event} {ms : List Mem} (before : valid l s)
    (accepted : play step l s m xs = some (ms,last)) :
    valid l last ∧ last.ticks = s.ticks + ms.length ∧ ms.length = (tape xs).length := by
  induction xs generalizing s m ms with
  | nil =>
    simp [play] at accepted
    obtain ⟨rfl,rfl⟩ := accepted
    exact ⟨before,rfl,rfl⟩
  | cons e xs ih =>
    cases h : e.pace l s with
    | none => simp [play,h] at accepted
    | some r =>
      obtain ⟨valid',count⟩ := controls_preserve_cursor before h
      cases w : e.wire? with
      | none =>
        simp [play,h,w] at accepted
        obtain ⟨v,n,len⟩ := ih valid' accepted
        simp [w] at count
        exact ⟨v, by omega, by simpa [tape,w] using len⟩
      | some b =>
        cases rest : play step l r (step {m with input:=b}) xs with
        | none => simp [play,h,w,rest] at accepted
        | some result =>
          obtain ⟨tail,c⟩ := result
          simp [play,h,w,rest] at accepted
          obtain ⟨rfl,rfl⟩ := accepted
          obtain ⟨v,n,len⟩ := ih valid' rest
          simp [w] at count
          exact ⟨v,by simp only [List.length_cons]; omega,by simp [tape,w] at len ⊢; exact len⟩


end WrelaVerify.TimeBridge
