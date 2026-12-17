import WrelaVerify.MindStability
import WrelaLang.DeclSpanParse

/-!
Local contracts for the actual checked ParAD DeltaNet law. The integral
rails model the named scalar functions and constants, and the polymorphic
routing theorems model the emitter's chronological loop. They are not an
end-to-end refinement proof of Wasm/WGSL. The smooth signed rank-one
expression is an interior surrogate, not a derivative of the integer floors.
-/
namespace WrelaVerify.LiveDeltaCredit

private abbrev dotShift : Nat := 12
private abbrev writeShift : Nat := 14
private abbrev decayShift : Nat := 15
private abbrev dotRadix : Int := 4096
private abbrev writeRadix : Int := 16384
private abbrev decayRadix : Int := 32768
private abbrev decayMultiplier : Int := 32400
private abbrev stateRail : Int := 16384
private abbrev fullWordFloor : Int := -32768
private abbrev fullWordCeil : Int := 32767
private abbrev resetMask : Nat := 256

/-- Connects the source-selected fixed-point shifts, rail-scale model, and
    the common denominator of the signed rank-one analysis. -/
theorem live_scale_constants_agree :
    (2 : Int)^dotShift = dotRadix ∧ (2 : Int)^writeShift = writeRadix ∧
    (2 : Int)^decayShift = decayRadix ∧
    writeRadix * dotRadix = 67108864 ∧
    (decayMultiplier * (writeRadix * dotRadix)) / decayRadix = 66355200 := by decide

open WrelaLang in
private def pinnedSteps (module : String) (source : ByteArray) : Option (List StepDecl) := do
  let .ok (unit, _) := declSpanParseUnit module source | none
  let [m] := unit.modules.filter (fun m => m.name == module) | none
  return m.items.filterMap fun
    | .stepDecl st => some { st with body := st.body.eraseSpans, span := WrelaCore.Span.empty }
    | _ => none

private def lawNames : List String :=
  ["deltanet_episode_dot_shift", "deltanet_episode_write_shift", "deltanet_episode_clear",
    "deltanet_episode_read", "deltanet_episode_error", "deltanet_episode_write"]

-- Same source constants as the model, checked using the real Wrela parser.
-- Only names, signatures and erased ASTs of these six steps participate.
-- This is a drift guard, not executable alternative model logic.
private def expectedLawSource : String :=
  "module MindTrainer {\n" ++
  s!"  step deltanet_episode_dot_shift() -> i32 \{ {dotShift} }\n" ++
  s!"  step deltanet_episode_write_shift() -> i32 \{ {writeShift} }\n" ++
  s!"  step deltanet_episode_clear(control: i32) -> i32 \{ control & {resetMask} }\n" ++
  s!"  step deltanet_episode_read(dot_q12: i32) -> i32 \{ clamp(dot_q12, -{stateRail}, {stateRail}) }\n" ++
  s!"  step deltanet_episode_error(v: i32, dot_q12: i32) -> i32 \{\n" ++
  s!"    let pred = clamp(dot_q12, {fullWordFloor}, {fullWordCeil});\n" ++
  s!"    clamp(v - pred, -{stateRail}, {stateRail})\n" ++
  "  }\n" ++
  s!"  step deltanet_episode_write(state_cell: i32, correction_q12: i32) -> i32 \{\n" ++
  s!"    let decay = (state_cell * {decayMultiplier}) >> {decayShift};\n" ++
  s!"    clamp(decay + clamp(correction_q12, {fullWordFloor}, {fullWordCeil}), -{stateRail}, {stateRail})\n" ++
  "  }\n}\n"

open WrelaLang in
/-- Bridge from real, current standard source bytes. Resolve the canonical
    MindTrainer definitions and reject same-name overrides in ByteLatentMind
    because the live ParAD resolver checks that module first. -/
def liveSourceMatches (mindTrainer byteLatent : ByteArray) : Bool :=
  match pinnedSteps "MindTrainer" mindTrainer, pinnedSteps "MindTrainer" expectedLawSource.toUTF8,
      pinnedSteps "ByteLatentMind" byteLatent with
  | some actual, some expected, some latent =>
      let select := fun (s : List StepDecl) => s.filter (fun st => lawNames.contains st.name)
      expected.length == lawNames.length && (select actual == expected) && (select latent).isEmpty
  | _, _, _ => false

def clip (lo hi x : Int) : Int := max lo (min hi x)

def correction (err key : Int) : Int := (err * key) / writeRadix

def nextState (old error key : Int) : Int :=
  clip (-stateRail) stateRail ((old * decayMultiplier) / decayRadix +
    clip fullWordFloor fullWordCeil (correction error key))

/-- Checked full-i32 conversion before a tighter named rail does not change it. -/
theorem wide_clip_then_live_clip (x lo hi : Int)
    (hlo : -2147483648 ≤ lo) (hhi : hi ≤ 2147483647) :
    clip lo hi (clip (-2147483648) 2147483647 x) = clip lo hi x := by
  unfold clip
  omega

private theorem int_abs_bound (x : Int) (n : Nat) :
    x.natAbs ≤ n ↔ -(n : Int) ≤ x ∧ x ≤ n := by
  rcases Int.natAbs_eq x with h | h <;> omega

private theorem mul_interval {x y : Int} {A B : Nat}
    (hx : -(A : Int) ≤ x ∧ x ≤ A) (hy : -(B : Int) ≤ y ∧ y ≤ B) :
    -((A * B : Nat) : Int) ≤ x * y ∧ x * y ≤ (A * B : Nat) := by
  apply (int_abs_bound (x*y) (A*B)).mp
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul ((int_abs_bound x A).mpr hx) ((int_abs_bound y B).mpr hy)

/-- The extra wide-port correction rail is inert for real softmax training:
  the RMS-normalized key and source error both already bound to ±16384. -/
theorem write_correction_within_training_rail {err key : Int}
    (he : -16384 ≤ err ∧ err ≤ 16384) (hk : -16384 ≤ key ∧ key ≤ 16384) :
    -16384 ≤ correction err key ∧ correction err key ≤ 16384 ∧
      clip (-32768) 32767 (correction err key) = correction err key := by
  have h := mul_interval (A := 16384) (B := 16384) he hk
  unfold correction clip writeRadix
  change -268435456 ≤ err*key ∧ err*key ≤ 268435456 at h
  omega

/-- The live cell's decay multiply fits a signed i32 whenever its old
    state is a preceding result or reset, and the next cell stays on that rail. -/
theorem live_decay_safe_and_state_invariant (old err key : Int)
    (h : -16384 ≤ old ∧ old ≤ 16384) :
    -2147483648 ≤ old*32400 ∧ old*32400 ≤ 2147483647 ∧
      -16384 ≤ nextState old err key ∧ nextState old err key ≤ 16384 := by
  unfold nextState clip stateRail decayMultiplier decayRadix fullWordFloor fullWordCeil
  omega

/-- One signed wide term fits even for a raw ABI i32 query/key. -/
theorem raw_dot_term_bound (s q : Int)
    (hs : -16384 ≤ s ∧ s ≤ 16384) (hq : -2147483648 ≤ q ∧ q ≤ 2147483647) :
    -35184372088832 ≤ s*q ∧ s*q ≤ 35184372088832 :=
  mul_interval (A := 16384) (B := 2147483648) hs ⟨hq.1, by omega⟩

private theorem dot_sum_bound (terms : List Int)
    (h : ∀ t ∈ terms, -35184372088832 ≤ t ∧ t ≤ 35184372088832) :
    -(terms.length : Int)*35184372088832 ≤ terms.sum ∧
      terms.sum ≤ (terms.length : Int)*35184372088832 := by
  induction terms with
  | nil => decide
  | cons t ts ih =>
    have ht := h t (List.mem_cons_self ..)
    have hs := ih fun v p => h v (List.mem_cons_of_mem _ p)
    simp only [List.length_cons, List.sum_cons, Int.natCast_add, Int.cast_ofNat_Int]
    omega

/-- No signed-i64 wrap in either live 32-tap dot, including raw ABI
    signed i32 inputs. Prefixes of the same dot are bounded as well. -/
theorem raw_dot_prefix_fits_signed64 (terms : List Int) (hlen : terms.length ≤ 32)
    (hterm : ∀ t ∈ terms, -35184372088832 ≤ t ∧ t ≤ 35184372088832) :
    -9223372036854775808 ≤ terms.sum ∧ terms.sum ≤ 9223372036854775807 := by
  have h := dot_sum_bound terms hterm
  omega

/-- The exact checked bitwise reset matches the epoch event over the live
    unpadded training metadata family (0..511, byte + one reset bit). -/
theorem checked_reset_mask_domain (word : BitVec 32) (h : word < 512) :
    (word &&& BitVec.ofNat 32 resetMask) ≠ 0 ↔ 256 ≤ word := by
  change word.toNat < 512 at h
  rw [ne_eq, BitVec.toNat_eq, BitVec.toNat_and]
  change ¬ word.toNat &&& 256 = 0 ↔ 256 ≤ word.toNat
  have hmod : (word.toNat &&& 256) % 256 = 0 := by
    simpa using (Nat.and_mod_two_pow (a := word.toNat) (b := 256) (n := 8))
  have qSmall : word.toNat / 256 < 2 := by omega
  have hdiv : (word.toNat &&& 256) / 256 = word.toNat / 256 := by
    have eq := Nat.and_div_two_pow (a := word.toNat) (b := 256) (n := 8)
    change (word.toNat &&& 256) / 256 = (word.toNat / 256) &&& 1 at eq
    rw [eq, Nat.and_comm, Nat.one_and_eq_mod_two, Nat.mod_eq_of_lt qSmall]
  have hcompose := Nat.mod_add_div (word.toNat &&& 256) 256
  omega

structure Row (Q K V : Type) where
  clear : Bool
  query : Q
  key : K
  value : V

section Ordered
variable {S Q K V O : Type}
variable (zero : S) (write : S → K → V → S) (read : S → Q → O)

def pre (zero state : S) (r : Row Q K V) : S :=
  if r.clear then zero else state

def advance (state : S) (r : Row Q K V) : S :=
  write (pre zero state r) r.key r.value

def readAt (init : S) (prior : List (Row Q K V)) (r : Row Q K V) : O :=
  read (pre zero (prior.foldl (advance zero write) init) r) r.query

/-- Same time, reset, and query: arbitrarily different key/value writes at
    that row cannot change its own pre-write observation. -/
theorem current_write_does_not_affect_read (init : S) (prior : List (Row Q K V))
    (clear : Bool) (q : Q) (ka kb : K) (va vb : V) :
    readAt zero write read init prior ⟨clear,q,ka,va⟩ =
      readAt zero write read init prior ⟨clear,q,kb,vb⟩ := rfl

/-- Same time, reset, key and value: changing only the query cannot change
    the state carried into any future observation. -/
theorem query_only_affects_this_read (init : S) (prior tail : List (Row Q K V))
    (clear : Bool) (qa qb : Q) (k : K) (v : V) (future : Row Q K V) :
    readAt zero write read init (prior ++ ⟨clear,qa,k,v⟩ :: tail) future =
      readAt zero write read init (prior ++ ⟨clear,qb,k,v⟩ :: tail) future := by
  simp only [readAt, List.foldl_append, List.foldl_cons]
  rfl

private theorem fold_from_reset (a b : S) (sameSuffix : List (Row Q K V))
    (hr : ∃ reset ∈ sameSuffix, reset.clear = true) :
    sameSuffix.foldl (advance zero write) a =
      sameSuffix.foldl (advance zero write) b := by
  induction sameSuffix generalizing a b with
  | nil => simp at hr
  | cons x xs ih =>
    rcases hr with ⟨event, he, hReset⟩
    simp only [List.mem_cons] at he
    rcases he with (rfl | ht)
    · simp [advance, pre, hReset]
    · simpa only [List.foldl_cons] using ih (advance zero write a x) (advance zero write b x) ⟨event,ht,hReset⟩

/-- Any shared reset in (writer, reader] cuts dependence on all older
    rows, even when the prefix length/content is entirely different. -/
theorem read_after_reset_ignores_arbitrary_older_epoch (initA initB : S)
    (pastA pastB shared : List (Row Q K V)) (current : Row Q K V)
    (hr : current.clear = true ∨ ∃ r ∈ shared, r.clear = true) :
    readAt zero write read initA (pastA ++ shared) current =
      readAt zero write read initB (pastB ++ shared) current := by
  simp only [readAt, List.foldl_append]
  rcases hr with (this | earlier)
  · simp [pre, this]
  · rw [fold_from_reset zero write _ _ shared earlier]

end Ordered

section Credit
variable {B C X : Type}

def pullTape (zero : C) (clear : B → Bool) (pull : B → C → C × X) :
    List B → C × List X
  | [] => (zero, [])
  | b :: bs =>
    let tail := pullTape zero clear pull bs
    let proposed := pull b tail.1
    (if clear b then zero else proposed.1, proposed.2 :: tail.2)

private theorem credit_same_prefix (zero : C) (clear : B → Bool) (pull : B → C → C × X)
    (older suffixA suffixB : List B)
    (h : (pullTape zero clear pull suffixA).1 = (pullTape zero clear pull suffixB).1) :
    (pullTape zero clear pull (older ++ suffixA)).1 =
      (pullTape zero clear pull (older ++ suffixB)).1 ∧
    (pullTape zero clear pull (older ++ suffixA)).2.take older.length =
      (pullTape zero clear pull (older ++ suffixB)).2.take older.length := by
  induction older with
  | nil => simp [h]
  | cons x xs ih =>
    simp only [List.cons_append, pullTape, List.length_cons, List.take_succ_cons,
      ih.1, ih.2]
    exact ⟨trivial, trivial⟩

/-- A reset cuts later cotangents to earlier shared traces, not the credit
    of its own (first in its epoch) write. No tensor or parallelism assumptions.
    The two suffixes can differ in length and cotangent content. -/
theorem reset_stops_backward_credit (zero : C) (clear : B → Bool) (pull : B → C → C × X)
    (older afterA afterB : List B) (reset : B) (hr : clear reset = true) :
    (pullTape zero clear pull (older ++ reset :: afterA)).2.take older.length =
      (pullTape zero clear pull (older ++ reset :: afterB)).2.take older.length :=
  (credit_same_prefix zero clear pull older _ _ (by simp [pullTape, hr])).2

theorem reset_row_keeps_its_write_credit (zero : C) (clear : B → Bool) (pull : B → C → C × X)
    (reset : B) (tail : List B) :
    (pullTape zero clear pull (reset :: tail)).2.head? =
      some (pull reset (pullTape zero clear pull tail).1).2 := rfl

end Credit

/-- Exact key-axis numerator for the smooth linearization on an active row:
    alpha = 32400/32768, beta = 1/4, and Q12 keys. Scale by
    common denominator 4*4096^2 = 67108864. -/
theorem smooth_key_axis_nonexpansion_iff (keySq : Int) (h : 0 ≤ keySq) :
    (-67108864 ≤ 66355200 - keySq ∧ 66355200 - keySq ≤ 67108864) ↔
      keySq ≤ 133464064 := by omega

/-- At ideal target RMS 2048 with 32 equally sized key words, the active
    interior is not nonexpansive. This concerns the surrogate only; rail
    masks can cut the actual propagation. -/
theorem nominal_32_key_exceeds_interior_bound :
    (66355200 : Int) - 32 * 2048 * 2048 < -67108864 := by decide

/-- Exact interior compare against the smooth recurrence before floors.
    The comparison uses a shared denominator 134217728. Every result lies
    strictly between -3 and +1 Q12-cell LSBs of the unrounded map, including
    negative products. Word wrap, active rails, and long-window error are
    separate conditions, not smuggled into a "rounded derivative." -/
theorem interior_floor_gap (state value key dot : Int)
    (hk : -16384 ≤ key ∧ key ≤ 16384)
    (hp : -32768 ≤ dot/4096 ∧ dot/4096 ≤ 32767)
    (he : -16384 ≤ value-dot/4096 ∧ value-dot/4096 ≤ 16384)
    (hs : -16384 ≤ (state*32400)/32768 + ((value-dot/4096)*key)/16384 ∧
      (state*32400)/32768 + ((value-dot/4096)*key)/16384 ≤ 16384) :
    let live := nextState state (clip (-16384) 16384 (value - clip (-32768) 32767 (dot/4096))) key
    let scaledSmooth := state*32400*4096 + (value*4096-dot)*key*2
    (-402653184 : Int) < live*134217728 - scaledSmooth ∧ live*134217728 - scaledSmooth < 134217728 := by
  dsimp only
  have hp' : clip (-32768) 32767 (dot/4096) = dot/4096 := by unfold clip; omega
  have he' : clip (-16384) 16384 (value-dot/4096) = value-dot/4096 := by unfold clip; omega
  have hw := (write_correction_within_training_rail he hk).2.2
  rw [hp', he']
  unfold nextState
  rw [hw]
  unfold correction clip
  have hS' : max (-16384) (min 16384 ((state*32400)/32768 + ((value-dot/4096)*key)/16384)) =
      (state*32400)/32768 + ((value-dot/4096)*key)/16384 := by omega
  rw [hS']
  let ep := (value-dot/4096)*key
  have hb0 : 0 ≤ dot % 4096 ∧ dot % 4096 ≤ 4095 := by omega
  have hb1 : 0 ≤ (state*32400) % 32768 ∧ (state*32400) % 32768 ≤ 32767 := by omega
  have hb2 : 0 ≤ ep % 16384 ∧ ep % 16384 ≤ 16383 := by omega
  have hprod := mul_interval (A := 4095) (B := 16384) (x := dot % 4096) (y := key) (by omega) hk
  change -67092480 ≤ (dot % 4096)*key ∧ (dot % 4096)*key ≤ 67092480 at hprod
  have dotSplit : dot = dot/4096*4096 + dot % 4096 := by omega
  have stateSplit : (state*32400)/32768*32768 = state*32400 - (state*32400)%32768 := by omega
  have eSplit : (ep/16384)*16384 = ep - ep%16384 := by omega
  have gap : (((state*32400)/32768 + ep/16384)*134217728) -
      (state*32400*4096 + (value*4096-dot)*key*2) =
      -(state*32400 % 32768)*4096 - (ep % 16384)*8192 + (dot % 4096)*key*2 := by
    have hdot : dot*key = (dot/4096*4096 + dot%4096)*key := congrArg (fun z : Int => z*key) dotSplit
    have hE : ep = (value-dot/4096)*key := rfl
    grind
  change -402653184 < (((state*32400)/32768 + ep/16384)*134217728) -
      (state*32400*4096 + (value*4096-dot)*key*2) ∧
      (((state*32400)/32768 + ep/16384)*134217728) - (state*32400*4096 + (value*4096-dot)*key*2) < 134217728
  rw [gap]
  omega

section SmoothEnergy
open WrelaVerify.MindStability (finSum listSumInt int_cauchy_schwarz)

private theorem int_sq_ge0 (x : Int) : 0 ≤ x*x := by
  simpa [Int.pow_succ] using Int.sq_nonneg x

private theorem masked_energy_le {T : Type} (ix : List T)
    (mask : T → Bool) (x : T → Int) :
    listSumInt (ix.map (fun i => (if mask i then x i*x i else 0))) ≤
      listSumInt (ix.map (fun i => x i*x i)) := by
  induction ix with
  | nil => simp [listSumInt]
  | cons i rest ih =>
    cases hb : mask i <;> simp only [hb, Bool.false_eq_true, ↓reduceIte, List.map_cons, listSumInt] at *
    · have hi := int_sq_ge0 (x i)
      omega
    · omega

private theorem energy_nonnegative {T : Type} (ix : List T) (x : T → Int) :
    0 ≤ listSumInt (ix.map (fun i => x i*x i)) := by
  induction ix with
  | nil => simp [listSumInt]
  | cons i rest ih =>
    simp only [List.map_cons, listSumInt] at *
    have hi := int_sq_ge0 (x i)
    omega

private theorem expand_rank_one_energy {T : Type} (ix : List T)
    (a q : Int) (x k : T → Int) :
    listSumInt (ix.map (fun i => (a*x i - k i*q)*(a*x i - k i*q))) =
      a*a*listSumInt (ix.map (fun i => x i*x i)) -
      2*a*q*listSumInt (ix.map (fun i => k i*x i)) +
      q*q*listSumInt (ix.map (fun i => k i*k i)) := by
  induction ix with
  | nil => simp [listSumInt]
  | cons i rest ih =>
    simp only [List.map_cons, listSumInt, ih]
    grind

private theorem norm_expression_le {sqK sqX dot : Int}
    (hX : 0 ≤ sqX) (hc : dot*dot ≤ sqK*sqX) (hk : sqK ≤ 133464064) :
    66355200*66355200*sqX + (sqK-2*66355200)*(dot*dot) ≤ 67108864*67108864*sqX := by
  by_cases ht : sqK ≤ 2*66355200
  · have hneg := Int.mul_nonpos_of_nonpos_of_nonneg (by omega : sqK-2*66355200 ≤ 0) (int_sq_ge0 dot)
    have ha := Int.mul_le_mul_of_nonneg_right
      (by decide : (66355200 : Int)*66355200 ≤ 67108864*67108864) hX
    omega
  · have hcoef : 0 ≤ sqK-2*66355200 := by omega
    have hunroll := Int.mul_le_mul_of_nonneg_left hc hcoef
    have expand : 66355200*66355200*sqX + (sqK-2*66355200)*(sqK*sqX) =
        (sqK-66355200)*(sqK-66355200)*sqX := by grind
    have hb := Int.mul_self_le_mul_self (by omega : 0 ≤ sqK-66355200)
      (by omega : sqK-66355200 ≤ 67108864)
    have hprod := Int.mul_le_mul_of_nonneg_right hb hX
    calc
      _ ≤ 66355200*66355200*sqX + (sqK-2*66355200)*(sqK*sqX) := Int.add_le_add_left hunroll _
      _ = (sqK-66355200)*(sqK-66355200)*sqX := expand
      _ ≤ _ := hprod

/-- Masked row-state derivative of the declared smooth-interior surrogate.
    Clearing output coordinates cannot invalidate the nonexpansion test on
    the exact squared Q12 key. This is a per-step bound only; it does not
    bound all injected read cotangents or justify treating integer floors
    as differentiable. With clipped prediction/error the rank-one term is
    zero; then the same reduction applies with the zero key. -/
theorem masked_rank_one_nonexpansive {n : Nat} (k x : Fin n → Int) (mask : Fin n → Bool)
    (hk : finSum (fun i => k i*k i) ≤ 133464064) :
    let dot := finSum (fun i => k i*x i)
    let f := fun i => 66355200*x i - k i*dot
    finSum (fun i => if mask i then f i*f i else 0) ≤
      67108864*67108864*finSum (fun i => x i*x i) := by
  dsimp only
  let q := finSum (fun i => k i*x i)
  let x2 := finSum (fun i => x i*x i)
  let k2 := finSum (fun i => k i*k i)
  let f := fun i => 66355200*x i - k i*q
  have hx : 0 ≤ x2 := energy_nonnegative (List.finRange n) x
  have hc : q*q ≤ k2*x2 := int_cauchy_schwarz k x
  have hf : finSum (fun i => f i*f i) =
      66355200*66355200*x2 + (k2-2*66355200)*(q*q) := by
    have hexpand := expand_rank_one_energy (List.finRange n) 66355200 q x k
    change finSum (fun i => f i*f i) = 66355200*66355200*x2 - 2*66355200*q*q + q*q*k2 at hexpand
    rw [hexpand]
    grind
  calc
    _ ≤ finSum (fun i => f i*f i) := masked_energy_le (List.finRange n) mask f
    _ = 66355200*66355200*x2 + (k2-2*66355200)*(q*q) := hf
    _ ≤ _ := norm_expression_le hx hc hk

/-- The bound is sharp: without the state masks, the key itself is an
    expanding direction as soon as the squared norm exceeds the cap. -/
theorem sharp_unmasked_expands_on_key {n : Nat} (k : Fin n → Int)
    (hk : 133464064 < finSum (fun i => k i*k i)) :
    67108864*67108864*finSum (fun i => k i*k i) <
      let dot := finSum (fun i => k i*k i)
      let f := fun i => 66355200*k i - k i*dot
      finSum (fun i => f i*f i) := by
  dsimp only
  let k2 := finSum (fun i => k i*k i)
  have hb : 133464064 < k2 := hk
  have hkPos : 0 < k2 := by omega
  let c := k2 - 66355200
  have hcPos : 67108864 < c := by omega
  have hp := Int.mul_pos (by omega : 0 < c - 67108864) (by omega : 0 < c + 67108864)
  have diff : (c - 67108864) * (c + 67108864) = c*c - 67108864*67108864 := by grind
  have hs : 67108864*67108864 < c*c := by omega
  have henergy := expand_rank_one_energy (List.finRange n) 66355200 k2 k k
  have hfold : 66355200*66355200*k2 - 2*66355200*k2*k2 + k2*k2*k2 = c*c*k2 := by
    dsimp [c]; grind
  change finSum (fun i => (66355200*k i - k i*k2)*(66355200*k i - k i*k2)) =
    66355200*66355200*k2 - 2*66355200*k2*k2 + k2*k2*k2 at henergy
  change 67108864*67108864*k2 <
    finSum (fun i => (66355200*k i - k i*k2)*(66355200*k i - k i*k2))
  rw [henergy, hfold]
  exact Int.mul_lt_mul_of_pos_right hs hkPos

end SmoothEnergy

end WrelaVerify.LiveDeltaCredit
