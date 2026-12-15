/- Read a versioned host audit in its original integer precision. The
   external verifier pins the first line separately from the event list. -/
import WrelaVerify.TimeBridge

namespace WrelaVerify.TimeBridge.Wire

def number (s : String) : Option Nat := do
  let v ← s.toNat?
  guard (toString v == s)
  return v

def u32 (s : String) : Option UInt32 := do
  let n ← number s
  guard (n < 2^32)
  return UInt32.ofNat n

def u64 (s : String) : Option UInt64 := do
  let n ← number s
  guard (n < 2^64)
  return UInt64.ofNat n

def i32 (s : String) : Option Int32 := do
  let v ← s.toInt?
  guard (toString v == s && -(2^31) ≤ v && v < 2^31)
  return Int32.ofInt v

structure Header where
  law : Law
  rate : Nat
  ticks : Nat
  deriving Repr, DecidableEq

def header (line : String) : Option Header := do
  let [1,origin,num,den,samples,us,error,jitter,limit,scale,g,n] ←
    (line.splitOn " ").mapM number | none
  let l : Law := ⟨origin,num,den,samples,us,error,jitter,limit,scale,⟨0,1⟩⟩
  guard (l.calibrated && decide (valid l (initial l g)) && 0 < n && n < 2^64)
  return ⟨l,g,n⟩

/-- Check the adapter's release reading separately from completion.
    A compliant completion cannot cover up an early release. -/
def record (l : Law) (s : Cursor) (line : String) : Option Event := do
  match line.splitOn " " with
  | ["0",raw,dt,rate,dot,whole,num,den,late,started] =>
    let hw ← u64 raw
    let release ← u64 started
    let g ← u32 rate
    let f : TimeFrame := ⟨hw,← u32 dt,g,← i32 dot,
      if g.toNat == one then .realtime else .burst,0⟩
    let fraction : Credit := ⟨← number num,← number den⟩
    guard (covers l.scale fraction && (late == "0" || late == "1") &&
      s.last ≤ release.toNat && release ≤ hw)
    let deadline := (← number whole)*l.scale + units l.scale fraction
    let r : Cursor := ⟨hw.toNat,s.gaps,s.ticks+1,deadline,g.toNat,false⟩
    guard (target l r ≤ actual l {r with last:=release.toNat})
    return .step ⟨f,r,late == "1"⟩ {}
  | ["2",start,raw,rate,gap] =>
    return .gap (← u64 start) ⟨← u64 raw,0,← u32 rate,0,.pausedResume,← u64 gap⟩
  | ["3",raw,rate] => return .select (← u64 raw) (← u32 rate)
  | _ => none

def verify (l : Law) (s : Cursor) : List String → Option Cursor
  | [] => some s
  | row :: rest => do
    let e ← record l s row
    let r ← e.pace l s
    verify l r rest

def check (h : Header) (lines : List String) : Option Cursor := do
  let l := h.law
  let s := initial l h.rate
  if l.calibrated && decide (valid l s) && h.ticks > 0 then
    let r ← verify l s lines
    if r.ticks == h.ticks then return r else none
  else none

theorem verify_sound {l : Law} {s r : Cursor} {xs : List String}
    (ok : verify l s xs = some r) (before : valid l s) :
    valid l r ∧ ∃ es : List Event, es.length = xs.length ∧
      r.ticks = s.ticks + (tape es).length ∧
      ∀ (step : WrelaCore.Mem → WrelaCore.Mem) (m : WrelaCore.Mem),
        play step l s m es = some (commitTrace step m (tape es),r) := by
  induction xs generalizing s with
  | nil =>
    simp [verify] at ok
    subst r
    exact ⟨before,[],rfl,rfl,fun _ _ => rfl⟩
  | cons row xs ih =>
    cases parse : record l s row with
    | none => simp [verify,parse] at ok
    | some e =>
      cases pace : e.pace l s with
      | none => simp [verify,parse,pace] at ok
      | some next =>
        simp [verify,parse,pace] at ok
        obtain ⟨inv,delta⟩ := controls_preserve_cursor before pace
        obtain ⟨hr,es,len,n,continuation⟩ := ih ok inv
        refine ⟨hr,e::es,by simp [len],?_,?_⟩
        · cases w : e.wire? <;> simp [tape,w] at delta n ⊢ <;> omega
        · intro step m
          cases w : e.wire? <;> simp [play,tape,w,pace,continuation,commitTrace] <;> rfl

theorem check_sound {h : Header} {xs : List String} {r : Cursor}
    (checked : check h xs = some r) :
    h.law.calibrated = true ∧ 0 < h.ticks ∧ valid h.law r ∧ r.ticks = h.ticks ∧
    ∃ es : List Event, es.length = xs.length ∧ (tape es).length = h.ticks ∧
      ∀ (step : WrelaCore.Mem → WrelaCore.Mem) (m : WrelaCore.Mem),
        play step h.law (initial h.law h.rate) m es =
          some (commitTrace step m (tape es),r) := by
  simp only [check] at checked
  split at checked <;> try contradiction
  rename_i good
  simp only [Bool.and_eq_true,decide_eq_true_eq] at good
  obtain ⟨⟨cfg,ok⟩,bound⟩ := good
  obtain ⟨t,run,post⟩ := Option.bind_eq_some_iff.mp checked
  split at post <;> try contradiction
  rename_i count
  cases post
  obtain ⟨inv,es,len,n,rest⟩ := verify_sound run ok
  simp only [initial,Nat.zero_add] at n
  exact ⟨cfg,bound,inv,beq_iff_eq.mp count,es,len,n.symm.trans (beq_iff_eq.mp count),rest⟩

end WrelaVerify.TimeBridge.Wire
