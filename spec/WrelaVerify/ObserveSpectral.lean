/- Exact reconstruction, including padded display rows. This proof uses
   the butterfly and the block sequence executed by parLinearOp. -/
import WrelaIR.ObserveRun

namespace WrelaVerify.Optics
open WrelaIR WrelaLang WrelaCore

def block (f : Nat → Int) (offset : Nat) : List Int :=
  (List.range 8).map fun j => f (offset + j)

theorem block_eight (f : Nat → Int) (b : Nat) :
    block f b = [f b, f (b+1), f (b+2), f (b+3), f (b+4), f (b+5), f (b+6), f (b+7)] :=
  rfl

theorem invert_block (f : Nat → Int) (b : Nat) :
    fwht8 (fwht8 (block f b)) = (block f b).map (fun x => 8*x) := by
  rw [block_eight]
  exact fwht8_involutive_scaled _ _ _ _ _ _ _ _

theorem recover_block (f : Nat → UInt8) (b lane : Nat) (h : lane < 8) :
    recoverChannel (fwht8 (block (fun i => (f i).toNat) b)) lane = f (b+lane) := by
  unfold recoverChannel
  rw [invert_block]
  simp only [block,List.getElem?_map,List.getElem?_range h,Option.map_some,Option.getD_some]
  have upper := (f (b+lane)).toNat_lt
  rw [show (max 0 (min 255 (8 * (↑(f (b+lane)).toNat : Int) / 8))).toNat =
       (f (b+lane)).toNat by omega]
  exact UInt8.ofNat_toNat

theorem length_fwht (xs : List Int) : (fwht8 xs).length = 8 := by
  simp only [fwht8]
  split <;> rfl

private theorem chunk_slice (b k : Nat) (xs : List Int)
    (steps : b < k) (full : 8*b+8 ≤ xs.length) :
    ((evalFwhtVec.chunk8 k xs).drop (8*b)).take 8 =
    fwht8 ((xs.drop (8*b)).take 8) := by
  induction b generalizing k xs with
  | zero =>
    cases k with
    | zero => omega
    | succ k =>
      have h : xs.length ≥ 8 := by omega
      have ne : xs ≠ [] := by intro e; simp [e] at h
      rw [evalFwhtVec.chunk8,ite_eq_left h] <;> try exact ne
      simp only [Nat.mul_zero,List.drop_zero]
      rw [List.take_append_of_le_length (by simp [length_fwht]),
          List.take_of_length_le (by simp [length_fwht])]
  | succ b ih =>
    cases k with
    | zero => omega
    | succ k =>
      have h : xs.length ≥ 8 := by omega
      have ne : xs ≠ [] := by intro e; simp [e] at h
      rw [evalFwhtVec.chunk8,ite_eq_left h] <;> try exact ne
      have tail := ih k (xs.drop 8) (by omega) (by rw [List.length_drop]; omega)
      rw [List.drop_drop] at tail
      rw [List.drop_append,List.drop_eq_nil_of_le (by rw [length_fwht]; omega),
          List.nil_append,length_fwht,show 8*(b+1)-8 = 8*b by omega,
          show 8*(b+1) = 8+8*b by omega]
      exact tail

theorem walsh_slice (b : Nat) (xs : List Int) (full : 8*b+8 ≤ xs.length) :
    ((evalFwhtVec xs).drop (8*b)).take 8 = fwht8 ((xs.drop (8*b)).take 8) := by
  have ne : xs ≠ [] := by intro e; rw [e,List.length_nil] at full; omega
  rw [evalFwhtVec] <;> try exact ne
  split
  · next h =>
      have size := eq_of_beq h
      rw [show b = 0 by omega,Nat.mul_zero,List.drop_zero,List.drop_zero,
        List.take_of_length_le (by simp [length_fwht]), List.take_of_length_le (by omega)]
  · exact chunk_slice _ _ _ (by omega) full

/-- A typed buffer represents a list at every valid address. -/
def Represents (read : Nat → Int) (xs : List Int) : Prop :=
  ∀ i, i < xs.length → xs[i]? = some (read i)

theorem represents_map (n : Nat) (f : Nat → Int) : Represents f ((List.range n).map f) := by
  intro i h
  simp only [List.length_map,List.length_range] at h
  rw [List.getElem?_map,List.getElem?_range h]; rfl

theorem block_of_represents (read : Nat → Int) (xs : List Int)
    (faithful : Represents read xs) (b : Nat) (full : b+8 ≤ xs.length) :
    block read b = (xs.drop b).take 8 := by
  apply List.ext_getElem?
  intro i
  rw [block,List.getElem?_map,List.getElem?_take,List.getElem?_drop]
  by_cases small : i < 8
  · rw [ite_eq_left small,faithful _ (by omega),List.getElem?_range small]
    rfl
  · rw [ite_eq_right small,List.getElem?_eq_none (by rw [List.length_range]; omega)]
    rfl

theorem length_chunk (k : Nat) (xs : List Int) :
    (evalFwhtVec.chunk8 k xs).length = xs.length := by
  induction k generalizing xs with
  | zero => rfl
  | succ k ih =>
    cases xs with
    | nil => rfl
    | cons x xs =>
      rw [evalFwhtVec.chunk8] <;> try exact List.cons_ne_nil _ _
      split
      · rw [List.length_append,length_fwht,ih,List.length_drop]; omega
      · rfl

theorem length_evalFwhtVec (xs : List Int) : (evalFwhtVec xs).length = xs.length := by
  cases xs with
  | nil => rfl
  | cons x xs =>
    rw [evalFwhtVec] <;> try exact List.cons_ne_nil _ _
    split
    · next h => rw [length_fwht,eq_of_beq h]
    · exact length_chunk _ _

theorem inverse_read (read : Nat → Int) (f : Nat → UInt8) (n b lane : Nat)
    (faithful : Represents read (evalFwhtVec ((List.range n).map fun i => (f i).toNat)))
    (full : 8*b+8 ≤ n) (h : lane < 8) :
    recoverChannel (block read (8*b)) lane = f (8*b+lane) := by
  have size : 8*b+8 ≤ ((List.range n).map (fun i => ((f i).toNat : Int))).length := by
    simpa using full
  rw [block_of_represents _ _ faithful _ (by rw [length_evalFwhtVec]; exact size),
    walsh_slice _ _ size, ← block_of_represents _ _ (represents_map _ _) _ size]
  exact recover_block _ _ _ h

theorem channel_inverse (w x y c : Nat) (hx : x < w) (hc : c < 3) :
    channelAddress w (24 * octetIndex w x y + c*8 + x%8) = (x,y,c) := by
  have inside : x/8 < blocksPerRow w := by unfold blocksPerRow; omega
  have nz : 0 < blocksPerRow w := by omega
  unfold channelAddress
  rw [show (24 * octetIndex w x y + c*8 + x%8) / 24 = octetIndex w x y by omega]
  have mx : octetIndex w x y % blocksPerRow w = x / 8 := by
    rw [octetIndex,Nat.mul_comm y,Nat.mul_add_mod,Nat.mod_eq_of_lt inside]
  have my : octetIndex w x y / blocksPerRow w = y := by
    rw [octetIndex,Nat.mul_comm y,Nat.mul_add_div nz,Nat.div_eq_of_lt inside,Nat.add_zero]
  simp only [mx,my]
  simp only [Prod.mk.injEq]
  exact ⟨by omega,trivial,by omega⟩

theorem channel_fits (w h x y c : Nat) (hx : x < w) (hy : y < h) (hc : c < 3) :
    24 * octetIndex w x y + c*8 + 8 ≤ 24 * blocksPerRow w * h := by
  have inside : x/8 < blocksPerRow w := by unfold blocksPerRow; omega
  have next : (y+1) * blocksPerRow w ≤ h * blocksPerRow w :=
    Nat.mul_le_mul_right _ hy
  rw [Nat.succ_mul] at next
  rw [octetIndex,Nat.mul_assoc,Nat.mul_comm (blocksPerRow w)]
  omega

def exactPoint (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h x y : Nat) : UInt8 × UInt8 × UInt8 :=
  let (ox,oy,oz) := pose.applyPoint 0 0 (-1024)
  shadePixelExactRGB sdf pose ox oy oz w h x y

theorem recover_component (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h x y c : Nat) (hx : x < w) (hy : y < h) (hc : c < 3)
    (read : Nat → Int)
    (faithful : Represents read (evalFwhtVec ((List.range (24 * blocksPerRow w * h)).map
      fun i => (displayChannel sdf pose w h 0 i).toNat))) :
    recoverChannel (block read (24 * octetIndex w x y + c*8)) (x%8) =
      (let (r,g,b) := exactPoint sdf pose w h x y
       if c == 0 then r else if c == 1 then g else b) := by
  have multiple : 24 * octetIndex w x y + c*8 = 8 * (3 * octetIndex w x y + c) := by omega
  have size := channel_fits w h x y c hx hy hc
  rw [multiple, inverse_read _ _ _ _ _ faithful (by omega) (by omega), ← multiple]
  unfold displayChannel
  rw [channel_inverse w x y c hx hc]
  simp only [exactPoint,ge_iff_le, Nat.not_le_of_lt hx, ite_false, beq_self_eq_true,ite_true]

/-- The three inverse butterflies give the native RGBA word for every
    valid pixel. The last octet of each row may have fewer than eight
    visible pixels. Its padding never contributes to another pixel. -/
theorem spectrum_pixel_exact (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h i : Nat) (hi : i < w*h) (read : Nat → Int)
    (faithful : Represents read (evalFwhtVec ((List.range (24 * blocksPerRow w * h)).map
      fun j => (displayChannel sdf pose w h 0 j).toNat))) :
    spectrumPixel read w i =
      (let (r,g,b) := exactPoint sdf pose w h (i%w) (i/w)
       packRgba8 r g b) := by
  have hw : 0 < w := Nat.pos_of_mul_pos_right (Nat.lt_of_le_of_lt i.zero_le hi)
  have hx := Nat.mod_lt i hw
  have hy : i/w < h := (Nat.div_lt_iff_lt_mul hw).mpr (by rwa [Nat.mul_comm h])
  have color := fun c (hc : c < 3) =>
    recover_component _ _ _ _ _ _ c hx hy hc _ faithful
  let atLane := fun c => recoverChannel (block read
    (24 * octetIndex w (i%w) (i/w) + c*8)) (i%w%8)
  change packRgba8 (atLane 0) (atLane 1) (atLane 2) = _
  unfold atLane
  rw [color 0 (by decide),color 1 (by decide),color 2 (by decide)]
  rfl

abbrev Color := UInt8 × UInt8 × UInt8

def triplet (q : Color) : List UInt8 := [q.1,q.2.1,q.2.2]

private theorem map_triples {α : Type} (g : UInt8 → UInt8 → UInt8 → α) (xs : List Color) :
    mapRgb g (xs.flatMap triplet) = xs.map (fun q => g q.1 q.2.1 q.2.2) := by
  induction xs with
  | nil => rfl
  | cons q tail ih =>
    simp only [List.flatMap_cons,triplet,List.cons_append,List.nil_append,mapRgb,List.map_cons]
    exact congrArg (_ :: ·) ih

theorem pixels_row_major {α : Type} (w h : Nat) (f : Nat → Nat → α) :
    ((List.range (w*h)).map fun i => f (i%w) (i/w)) =
    ((List.range h).flatMap fun y => (List.range w).map fun x => f x y) := by
  induction h with
  | zero => simp
  | succ h ih =>
    rw [Nat.mul_succ,List.range_add,List.map_append,ih,List.range_succ,
      List.flatMap_append,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.map_map]
    apply congrArg (_ ++ ·)
    apply List.map_congr_left
    intro x hx
    have lt := List.mem_range.mp hx
    simp only [Function.comp_apply,Nat.mul_add_mod,Nat.mod_eq_of_lt lt,
      Nat.mul_add_div (show 0 < w by omega),Nat.div_eq_of_lt lt,Nat.add_zero]

def exactColors (sdf : Int → Int → Int → Int) (pose : Pga16Motor) (w h : Nat) : List Color :=
  (List.range (w*h)).map fun i => exactPoint sdf pose w h (i%w) (i/w)

theorem reference_rgb (sdf : Int → Int → Int → Int) (pose : Pga16Motor) (w h : Nat) :
    (evalObserveWithSdf sdf pose w h 0).rgb = (exactColors sdf pose w h).flatMap triplet := by
  rw [exactColors,pixels_row_major,List.flatMap_assoc]
  simp only [List.flatMap_map]
  rfl

theorem reference_rgba (sdf : Int → Int → Int → Int) (pose : Pga16Motor) (w h : Nat) :
    (evalObserveWithSdf sdf pose w h 0).rgbaPacked =
      ((List.range (w*h)).map fun i =>
        let (r,g,b) := exactPoint sdf pose w h (i%w) (i/w)
        packRgba8 r g b) := by
  change mapRgb packRgba8 (evalObserveWithSdf sdf pose w h 0).rgb = _
  rw [reference_rgb,map_triples,exactColors,List.map_map]
  rfl

theorem reference_wht (sdf : Int → Int → Int → Int) (pose : Pga16Motor) (w h : Nat) :
    (evalObserveWithSdf sdf pose w h 0).whtTiles =
      evalFwhtVec ((List.range (w*h)).map (sensorChannel sdf pose w h)) := by
  let luma := fun (r g b : UInt8) => ((r.toNat + 2 * g.toNat + b.toNat) / 4 : Int)
  change evalFwhtVec (mapRgb luma (evalObserveWithSdf sdf pose w h 0).rgb) = _
  rw [reference_rgb,map_triples,exactColors,List.map_map]
  rfl

def Sample (v : Int) : Prop := 0 ≤ v ∧ v ≤ 255
def Coeff (v : Int) : Prop := -2040 ≤ v ∧ v ≤ 2040

theorem sensor_range (sdf : Int → Int → Int → Int) (pose : Pga16Motor) (w h i : Nat) :
    Sample (sensorChannel sdf pose w h i) := by
  let q := exactPoint sdf pose w h (i%w) (i/w)
  change Sample ((↑q.1.toNat + 2 * ↑q.2.1.toNat + ↑q.2.2.toNat : Int) / 4)
  have r := q.1.toNat_lt
  have g := q.2.1.toNat_lt
  have b := q.2.2.toNat_lt
  unfold Sample
  omega

theorem block_range (xs : List Int) (valid : ∀ v ∈ xs, Sample v) :
    ∀ v ∈ fwht8 xs, Coeff v := by
  have padded : ∀ v ∈ (xs ++ List.replicate 8 0).take 8, Sample v := by
    intro v hv
    rcases List.mem_append.mp (List.mem_of_mem_take hv) with h|h
    · exact valid v h
    · simp at h
      rw [h]; unfold Sample; decide
  simp only [fwht8]
  split
  · next x0 x1 x2 x3 x4 x5 x6 x7 e =>
      rw [e] at padded
      simp [Sample,Coeff] at padded ⊢
      omega
  · simp [Coeff]

private theorem chunk_range (k : Nat) (xs : List Int) (valid : ∀ v ∈ xs, Sample v) :
    ∀ v ∈ evalFwhtVec.chunk8 k xs, Coeff v := by
  have input : ∀ v ∈ xs, Coeff v := by
    intro v h
    have hv := valid v h
    unfold Sample at hv
    unfold Coeff
    omega
  induction k generalizing xs with
  | zero => exact input
  | succ k ih =>
    cases xs with
    | nil => exact input
    | cons x xs =>
      rw [evalFwhtVec.chunk8] <;> try exact List.cons_ne_nil _ _
      split
      · intro v hv
        rcases List.mem_append.mp hv with a|b
        · exact block_range _ (fun z h => valid z (List.mem_of_mem_take h)) _ a
        · exact ih _ (fun z h => valid z (List.mem_of_mem_drop h))
            (fun z h => input z (List.mem_of_mem_drop h)) _ b
      · exact input

theorem walsh_range (xs : List Int) (valid : ∀ v ∈ xs, Sample v) :
    ∀ v ∈ evalFwhtVec xs, Coeff v := by
  cases xs with
  | nil => simp [evalFwhtVec]
  | cons x xs =>
    rw [evalFwhtVec] <;> try exact List.cons_ne_nil _ _
    split
    · exact block_range _ valid
    · exact chunk_range _ _ valid

theorem display_samples (sdf : Int → Int → Int → Int) (pose : Pga16Motor) (w h n : Nat) :
    ∀ v ∈ ((List.range n).map (fun i => ((displayChannel sdf pose w h 0 i).toNat : Int))),
      Sample v := by
  intro v hv
  obtain ⟨i,_,rfl⟩ := List.mem_map.mp hv
  have enough := (displayChannel sdf pose w h 0 i).toNat_lt
  unfold Sample
  omega

end WrelaVerify.Optics
