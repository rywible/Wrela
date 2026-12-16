//! Embodied physical environments strictly coupled through `BlanketScope` (`SensoryPacket`):
//!
//! - **Gate A (`CompositionalGroundingWorld`)**:
//!   Physical 3D room with multi-ray LOS raycasting, spectral RGB reflectance, geometric ray
//!   depth/width/curvature profiles, multi-tick physical object motion, physical opaque wall
//!   occlusion (for the matched blind-occluded control), and an opaque multi-token acoustic
//!   utterance stream `[BOS, <color>, <shape>, <action>, EOS]` over `vocab = 256`.
//!   - 4 colors x 4 shapes x 4 actions = 64 compositions.
//!   - Strict balanced 3-way Latin-cube split: 48 training compositions vs 16 **strictly held-out
//!     unseen `(color, shape, action)` compositions** (`(c + s + a) % 4 == 0`, zero pairwise
//!     spurious correlation across all 3 physical factors!).
//!
//! - **Gate B (`SpatialGridRuleWorld`)**:
//!   Unseen multi-step 2D `8x8` multi-color (`C = 6`) spatial transformation puzzles
//!   (rigid translation, reflection, 90-deg rotation, transpose, color-remap+shift, sprite stamp).
//!   - Every puzzle presents 2 sequential demonstration pairs `(in_1 -> out_1, in_2 -> out_2)`
//!     via `SensoryPacket.grid_patch` (ZERO rule IDs!), followed by an unseen 3rd query grid.
//!   - Training puzzles and held-out test puzzles use strictly disjoint sprite configurations
//!     and layouts (and blind-occluded control zeroes out visual `grid_patch`!).

use crate::real_mind::backbone::{
    clamp_i16, DetRng, GRID_CELLS, GRID_COLORS, GRID_SIDE, MAX_UTT_LEN, SENSORY_GRID_DIM,
    SENSORY_POINT_DIM, SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
use crate::real_mind::SensoryPacket;

// ============================================================================
// Gate A: Embodied Compositional Ostensive Grounding World
// ============================================================================

pub const NUM_COLORS: usize = 4;
pub const NUM_SHAPES: usize = 4;
pub const NUM_ACTIONS: usize = 4;
pub const TOTAL_COMPOSITIONS: usize = NUM_COLORS * NUM_SHAPES * NUM_ACTIONS; // 64

/// Reserved framing tokens (opaque IDs chosen arbitrarily from 0..256).
pub const TOK_BOS: u16 = 1;
pub const TOK_EOS: u16 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Composition {
    pub color: usize,  // 0..4
    pub shape: usize,  // 0..4
    pub action: usize, // 0..4
}

impl Composition {
    #[inline]
    pub const fn id(&self) -> usize {
        (self.color * NUM_SHAPES + self.shape) * NUM_ACTIONS + self.action
    }
}

/// Deterministic physical room generating multi-tick `SensoryPacket` rays + opaque acoustic words.
#[derive(Clone, Debug)]
pub struct CompositionalGroundingWorld {
    /// Arbitrary opaque token IDs per color/shape/action (unknown to `AgentMindV2`!).
    pub color_tokens: [u16; NUM_COLORS],
    pub shape_tokens: [u16; NUM_SHAPES],
    pub action_tokens: [u16; NUM_ACTIONS],
    pub train_set: Vec<Composition>,
    pub heldout_set: Vec<Composition>,
}

impl CompositionalGroundingWorld {
    pub fn new(world_seed: u64) -> Self {
        let mut rng = DetRng::new(world_seed ^ 0xa5a5_5a5a_1357_9bdf);
        // Sample 12 strictly distinct opaque token IDs from [16..240]
        let mut used = [false; 256];
        let mut pick = || -> u16 {
            loop {
                let t = 16 + rng.next_usize(220);
                if !used[t] {
                    used[t] = true;
                    return t as u16;
                }
            }
        };
        let color_tokens = [pick(), pick(), pick(), pick()];
        let shape_tokens = [pick(), pick(), pick(), pick()];
        let action_tokens = [pick(), pick(), pick(), pick()];

        // Strict balanced 3-way Latin-cube compositional held-out split:
        // Hold out all 16 compositions where `(color + shape + action) % 4 == 0` (48 train / 16 held-out).
        // - ZERO held-out `(color, shape, action)` triple EVER appears during training!
        // - Every color (0..4), shape (0..4), action (0..4), AND every pair `(c, s)`, `(c, a)`, `(s, a)`
        //   is perfectly balanced across training (zero spurious negative pairwise correlation!),
        //   testing genuine 3-way compositional recombination of grounded physical attributes.
        let mut train_set = Vec::with_capacity(48);
        let mut heldout_set = Vec::with_capacity(16);
        for c in 0..NUM_COLORS {
            for s in 0..NUM_SHAPES {
                for a in 0..NUM_ACTIONS {
                    let comp = Composition {
                        color: c,
                        shape: s,
                        action: a,
                    };
                    if (c + s + a) % 4 == 0 {
                        heldout_set.push(comp);
                    } else {
                        train_set.push(comp);
                    }
                }
            }
        }
        assert_eq!(train_set.len(), 48);
        assert_eq!(heldout_set.len(), 16);

        Self {
            color_tokens,
            shape_tokens,
            action_tokens,
            train_set,
            heldout_set,
        }
    }

    /// Physical multi-token utterance sequence: `[color_tok, shape_tok, action_tok, EOS]`
    /// (predicted autoregressively starting from `TOK_BOS`).
    pub fn utterance_targets(&self, comp: Composition) -> Vec<u16> {
        vec![
            self.color_tokens[comp.color],
            self.shape_tokens[comp.shape],
            self.action_tokens[comp.action],
            TOK_EOS,
        ]
    }

    /// Physical RGB spectral reflectance (Q12) for the 4 surface materials.
    fn surface_spectrum(color: usize) -> [i16; 3] {
        match color {
            0 => [3600, 480, 420],  // Crimson
            1 => [420, 640, 3580],  // Azure
            2 => [460, 3520, 580],  // Emerald
            _ => [3480, 2960, 360], // Amber
        }
    }

    /// Physical 8-ray depth/width/normal/curvature silhouette (Q12) for 4 distinct 3D geometries:
    /// narrow central pillar, wide flat slab, slanted diagonal wedge, and twin-column hollow arch.
    /// Geometrically orthogonal even under arbitrary global `depth_shift` & `action` motion!
    fn shape_ray_profile(shape: usize) -> [i16; 8] {
        match shape {
            // 0: Narrow central pillar — close central core, far background on left & right edges
            0 => [3400, 3300, 1100, 1000, 1000, 1100, 3300, 3400],
            // 1: Wide flat slab — uniform close depth across all 8 horizontal rays
            1 => [1450, 1420, 1400, 1380, 1380, 1400, 1420, 1450],
            // 2: Slanted diagonal wedge — monotonic depth ramp from near-left to far-right
            2 => [900, 1250, 1600, 1950, 2300, 2650, 3000, 3350],
            // 3: Twin-column hollow arch — close left/right columns with deep hollow center
            _ => [1050, 1150, 3350, 3450, 3450, 3350, 1150, 1050],
        }
    }

    /// Physical 3D motion velocity `(vx, vy, vz)` and spin signature across 4 ticks for the 4 actions.
    fn action_kinematics(action: usize, tick: usize) -> [i16; 4] {
        let t = tick as i16;
        match action {
            0 => [0, 0, -420 * (t + 1), 120],               // Approach (decreasing z depth)
            1 => [0, 480 * (t + 1), 0, 240],                // Lift (rising y elevation)
            2 => [520 * (t + 1), 0, 180 * (t + 1), -180],   // Push (lateral +x & away)
            _ => {
                // Orbit (oscillating x/z circular path)
                let ox = [480, 0, -480, 0][tick % 4];
                let oz = [0, 480, 0, -480][tick % 4];
                [ox, 80, oz, 640]
            }
        }
    }

    /// Render a 4-tick embodied physical observation sequence for `comp`.
    /// When `occluded_by_wall == true` (the **blind-occluded control**):
    /// - A physical opaque wall sits at `z = 600` blocking visual LOS to the object.
    /// - Every visual ray hits the flat gray wall (identical wall depth & gray spectrum).
    /// - `pointing_coords` and the acoustic stream remain **100% identical** to the sighted run!
    pub fn render_episode(
        &self,
        comp: Composition,
        occluded_by_wall: bool,
        rng: &mut DetRng,
    ) -> Vec<SensoryPacket> {
        let base_x = rng.next_signed(380) as i16;
        let base_y = rng.next_signed(260) as i16;
        let base_z = (1800 + rng.next_signed(220)) as i16;
        let spec = Self::surface_spectrum(comp.color);
        let prof = Self::shape_ray_profile(comp.shape);

        let mut packets = Vec::with_capacity(4);
        for tick in 0..4 {
            let kin = Self::action_kinematics(comp.action, tick);
            let px = base_x.saturating_add(kin[0]);
            let py = base_y.saturating_add(kin[1]);
            let pz = base_z.saturating_add(kin[2]);

            // Physical pointing coordinates (zero-centered around room midpoint, identical for sighted & blind!)
            let pointing_coords: [i16; SENSORY_POINT_DIM] = [
                base_x,
                base_y,
                base_z - 1800,
                ((tick as i16) * 2 - 3) * 128,
            ];

            let mut ray_features = [0i16; SENSORY_RAY_DIM];
            if occluded_by_wall {
                // Physical opaque wall blocks all 8 visual rays -> uniform flat wall contrast
                // (retinal mean-centered identically to sighted condition)
                for r in 0..8 {
                    let jitter = rng.next_signed(32) as i16;
                    ray_features[r] = (-1200i16).saturating_add(jitter); // flat wall depth - 1800
                    ray_features[8 + r] = (-200i16).saturating_add(jitter); // flat wall gray R - 1800
                    ray_features[16 + r] = (-200i16).saturating_add(jitter); // flat wall gray G - 1800
                    ray_features[24 + r] = (-200i16).saturating_add(jitter); // flat wall gray B - 1800
                }
            } else {
                // Clear physical LOS: rays intersect the actual 3D object with realistic integer noise,
                // retinal mean-centered around ambient room midpoint (1800) identically to occluded eye!
                let depth_shift = (pz - 1800) / 2;
                for r in 0..8 {
                    let jitter = rng.next_signed(48) as i16;
                    let d_ray = prof[r]
                        .saturating_sub(1800)
                        .saturating_add(depth_shift)
                        .saturating_add(jitter);
                    ray_features[r] = clamp_i16(d_ray as i32);

                    let on_obj = prof[r] < 3000;
                    let rr = if on_obj { spec[0] - 1800 } else { -1480 };
                    let gg = if on_obj { spec[1] - 1800 } else { -1480 };
                    let bb = if on_obj { spec[2] - 1800 } else { -1480 };
                    let parallax_x = (px / 4).saturating_add(kin[0] / 2);
                    let parallax_y = (py / 4).saturating_add(kin[1] / 2);
                    let parallax_s = kin[3];
                    ray_features[8 + r] = clamp_i16(rr as i32 + parallax_x as i32 + jitter as i32);
                    ray_features[16 + r] = clamp_i16(gg as i32 + parallax_y as i32 + jitter as i32);
                    ray_features[24 + r] = clamp_i16(bb as i32 + parallax_s as i32 + jitter as i32);
                }
            }

            let mut proprioception = [0i16; SENSORY_PROPRIO_DIM];
            proprioception[0] = ((tick as i16) * 2 - 3) * 128;
            proprioception[1] = if occluded_by_wall { -256 } else { 256 };

            packets.push(SensoryPacket {
                ray_features,
                pointing_coords,
                acoustic_tokens: [0u16; MAX_UTT_LEN],
                acoustic_len: 0,
                proprioception,
                grid_patch: [0i16; SENSORY_GRID_DIM],
                grid_len: 0,
            });
        }
        packets
    }
}

// ============================================================================
// Gate B: Unseen Multi-Step 2D Spatial / Grid Transformation World (8x8, C=6)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpatialRule {
    /// 2D rigid translation right by +2 cols, down by +1 row
    TranslateRightDown,
    /// 2D rigid translation left by -1 col, up by -2 rows
    TranslateLeftUp,
    /// Horizontal mirror reflection across vertical centerline `(r, c) -> (r, 7 - c)`
    MirrorHorizontal,
    /// Vertical mirror reflection across horizontal centerline `(r, c) -> (7 - r, c)`
    MirrorVertical,
    /// 90-degree clockwise 2D rotation `(r, c) -> (c, 7 - r)`
    Rotate90Cw,
    /// Main-diagonal 2D transpose `(r, c) -> (c, r)`
    TransposeDiag,
    /// 2D Sprite stamp/replicate: keep original AND stamp copy shifted by `(0, +3)`
    StampShiftRight3,
    /// Color-cyclic remap `(c -> (c % 5) + 1 for c > 0)` combined with horizontal mirror
    MirrorAndCycleColor,
    /// Held-out 9th rule (NEVER in training set!) for few-shot online adaptation test:
    /// 90-degree counter-clockwise 2D rotation `(r, c) -> (7 - c, r)`
    Rotate90CcwHeldOut,
}

pub const ALL_SPATIAL_RULES: [SpatialRule; 8] = [
    SpatialRule::TranslateRightDown,
    SpatialRule::TranslateLeftUp,
    SpatialRule::MirrorHorizontal,
    SpatialRule::MirrorVertical,
    SpatialRule::Rotate90Cw,
    SpatialRule::TransposeDiag,
    SpatialRule::StampShiftRight3,
    SpatialRule::MirrorAndCycleColor,
];

impl SpatialRule {
    /// Apply the exact 2D spatial rule to an `8x8` multi-color grid (`0` = background, `1..6` = colors).
    pub fn apply(self, src: &[u8; GRID_CELLS]) -> [u8; GRID_CELLS] {
        let mut dst = [0u8; GRID_CELLS];
        for r in 0..GRID_SIDE {
            for c in 0..GRID_SIDE {
                let v = src[r * GRID_SIDE + c];
                if v == 0 {
                    continue;
                }
                match self {
                    SpatialRule::TranslateRightDown => {
                        let nr = (r + 1) % GRID_SIDE;
                        let nc = (c + 2) % GRID_SIDE;
                        dst[nr * GRID_SIDE + nc] = v;
                    }
                    SpatialRule::TranslateLeftUp => {
                        let nr = (r + GRID_SIDE - 2) % GRID_SIDE;
                        let nc = (c + GRID_SIDE - 1) % GRID_SIDE;
                        dst[nr * GRID_SIDE + nc] = v;
                    }
                    SpatialRule::MirrorHorizontal => {
                        dst[r * GRID_SIDE + (GRID_SIDE - 1 - c)] = v;
                    }
                    SpatialRule::MirrorVertical => {
                        dst[(GRID_SIDE - 1 - r) * GRID_SIDE + c] = v;
                    }
                    SpatialRule::Rotate90Cw => {
                        dst[c * GRID_SIDE + (GRID_SIDE - 1 - r)] = v;
                    }
                    SpatialRule::TransposeDiag => {
                        dst[c * GRID_SIDE + r] = v;
                    }
                    SpatialRule::StampShiftRight3 => {
                        dst[r * GRID_SIDE + c] = v;
                        let nc = (c + 3) % GRID_SIDE;
                        dst[r * GRID_SIDE + nc] = v;
                    }
                    SpatialRule::MirrorAndCycleColor => {
                        let new_c = ((v as usize) % (GRID_COLORS - 1)) + 1;
                        dst[r * GRID_SIDE + (GRID_SIDE - 1 - c)] = new_c as u8;
                    }
                    SpatialRule::Rotate90CcwHeldOut => {
                        dst[(GRID_SIDE - 1 - c) * GRID_SIDE + r] = v;
                    }
                }
            }
        }
        dst
    }
}

/// One complete ARC-style multi-step 2D spatial puzzle:
/// 2 sequential demonstration pairs `(demo1_in -> demo1_out, demo2_in -> demo2_out)`
/// + 1 unseen query pair `(query_in -> query_out)`.
#[derive(Clone, Debug)]
pub struct SpatialPuzzle {
    pub rule: SpatialRule,
    pub demo1_in: [u8; GRID_CELLS],
    pub demo1_out: [u8; GRID_CELLS],
    pub demo2_in: [u8; GRID_CELLS],
    pub demo2_out: [u8; GRID_CELLS],
    pub query_in: [u8; GRID_CELLS],
    pub query_out: [u8; GRID_CELLS],
}

/// Generate a random 2D `8x8` grid with 1–2 structured multi-cell sprites (L-shapes, T-shapes,
/// 2x2 blocks, 3-cell bars, diagonal arms) strictly drawn from either the training sprite
/// family (`heldout == false`) or a strictly disjoint held-out sprite family (`heldout == true`)!
pub fn sample_sprite_grid(rng: &mut DetRng, heldout: bool) -> [u8; GRID_CELLS] {
    // Disjoint sprite geometries between training and held-out evaluation!
    const TRAIN_SHAPES: [&[(usize, usize)]; 4] = [
        &[(0, 0), (0, 1), (1, 0)],                 // Small L
        &[(0, 0), (0, 1), (0, 2)],                 // Horizontal 3-bar
        &[(0, 0), (1, 0), (2, 0)],                 // Vertical 3-bar
        &[(0, 0), (0, 1), (1, 0), (1, 1)],         // 2x2 square
    ];
    const HELDOUT_SHAPES: [&[(usize, usize)]; 4] = [
        &[(0, 1), (1, 0), (1, 1), (1, 2)],         // T-tetromino
        &[(0, 0), (1, 1), (2, 2)],                 // 3-cell diagonal
        &[(0, 0), (0, 2), (1, 1)],                 // V-chevron
        &[(0, 1), (1, 0), (2, 1), (1, 2)],         // 4-cell diamond ring
    ];

    let mut grid = [0u8; GRID_CELLS];
    let shapes = if heldout {
        &HELDOUT_SHAPES[..]
    } else {
        &TRAIN_SHAPES[..]
    };
    let n_sprites = 1 + rng.next_usize(2);
    for _ in 0..n_sprites {
        let sh = shapes[rng.next_usize(shapes.len())];
        let max_dr = sh.iter().map(|&(dr, _)| dr).max().unwrap_or(0);
        let max_dc = sh.iter().map(|&(_, dc)| dc).max().unwrap_or(0);
        let color = (1 + rng.next_usize(GRID_COLORS - 1)) as u8;
        let r0 = rng.next_usize(GRID_SIDE - max_dr);
        let c0 = rng.next_usize(GRID_SIDE - max_dc);
        for &(dr, dc) in sh {
            grid[(r0 + dr) * GRID_SIDE + (c0 + dc)] = color;
        }
    }
    grid
}

pub fn sample_spatial_puzzle(rule: SpatialRule, rng: &mut DetRng, heldout: bool) -> SpatialPuzzle {
    let demo1_in = sample_sprite_grid(rng, heldout);
    let demo1_out = rule.apply(&demo1_in);
    let demo2_in = sample_sprite_grid(rng, heldout);
    let demo2_out = rule.apply(&demo2_in);
    let query_in = sample_sprite_grid(rng, heldout);
    let query_out = rule.apply(&query_in);
    SpatialPuzzle {
        rule,
        demo1_in,
        demo1_out,
        demo2_in,
        demo2_out,
        query_in,
        query_out,
    }
}

/// Convert a 2D `8x8` grid into a `SensoryPacket` crossing `BlanketScope` (ZERO rule IDs!).
/// When `blind_occluded == true`, the visual grid patch is blocked/zeroed out.
pub fn grid_to_sensory_packet(
    grid: &[u8; GRID_CELLS],
    phase_tag: i16,
    blind_occluded: bool,
) -> SensoryPacket {
    let mut grid_patch = [0i16; SENSORY_GRID_DIM];
    if !blind_occluded {
        for i in 0..GRID_CELLS {
            // Zero for background so sparse 2D sprites produce clean non-DC sensory activations.
            grid_patch[i] = if grid[i] == 0 {
                0
            } else {
                1024 + ((grid[i] as i16) - 1) * 640
            };
        }
    }
    let mut proprioception = [0i16; SENSORY_PROPRIO_DIM];
    proprioception[0] = phase_tag;
    SensoryPacket {
        ray_features: [0i16; SENSORY_RAY_DIM],
        pointing_coords: [0i16; SENSORY_POINT_DIM],
        acoustic_tokens: [0u16; MAX_UTT_LEN],
        acoustic_len: 0,
        proprioception,
        grid_patch,
        grid_len: if blind_occluded { 0 } else { GRID_CELLS as u8 },
    }
}

/// Render a 4-tick demonstration sequence `(demo1_in, demo1_out, demo2_in, demo2_out)`
/// as `SensoryPacket`s crossing `BlanketScope` (ZERO rule IDs!).
pub fn puzzle_demo_packets(puzzle: &SpatialPuzzle, blind_occluded: bool) -> Vec<SensoryPacket> {
    vec![
        grid_to_sensory_packet(&puzzle.demo1_in, 512, blind_occluded),
        grid_to_sensory_packet(&puzzle.demo1_out, 1536, blind_occluded),
        grid_to_sensory_packet(&puzzle.demo2_in, 2560, blind_occluded),
        grid_to_sensory_packet(&puzzle.demo2_out, 3584, blind_occluded),
    ]
}
