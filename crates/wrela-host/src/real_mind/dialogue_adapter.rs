//! Live `DialogueResident` adapter connecting the genuine 3.25M-parameter pure-integer
//! `BlanketEnforcedResident` (`AgentMindV2`) directly to `wrela_host::dialogue_channel::DialogueWorld`
//! and `wrela_web::dialogue_server::DialogueSessionServer`.
//!
//! Strict anti-telepathy & zero-template invariants:
//! - Consumes ONLY `PhysicalSensoryTurn` (physically propagated acoustic tokens, dual-LOS verified
//!   raw `[i16; 8]` material signatures, visible object signatures, and resident proprioception).
//! - ZERO ground-truth object labels, ZERO hardcoded English words, ZERO reply templates, ZERO floats!
//! - Vocabulary IDs (`16..240`) are assigned dynamically strictly from acoustic tokens physically
//!   received over the channel; an untrained or acoustically isolated resident emits zero words.
//! - Online awake turns run genuine 3.25M-param Online E-Prop + `EpisodicSemanticMemory` recording;
//!   `/api/sleep` runs genuine Sleep Integer-Muon / ParAD multi-tick BPTT; silent pointing queries
//!   run strictly zero-update free-running autoregressive decoding!

use std::collections::BTreeMap;
use std::path::Path;

use crate::dialogue_channel::{
    DialogueResident, Dir3Q14, PhonemeToken, PhysicalSensoryTurn, ResidentObservableTelemetry,
    ResidentResponse, SleepConsolidationReport, Vec3Mm, DEFAULT_TOKEN_INTENSITY_MJ,
    MAX_UTTERANCE_TOKENS, TOKEN_ARTICULATION_HEAT_MJ, UTTERANCE_INIT_HEAT_MJ,
};
use crate::real_mind::backbone::{
    clamp_i16, MindAccounting, MindConfig, MoeLayerDispatcher, MAX_UTT_LEN, SENSORY_GRID_DIM,
    SENSORY_POINT_DIM, SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
use crate::real_mind::checkpoint::{
    decode_wmind_bytes, encode_wmind_bytes, load_wmind_from_path, save_wmind_to_path,
};
use crate::real_mind::grounding_world::{TOK_BOS, TOK_EOS};
use crate::real_mind::kbank_mcts::KBank;
use crate::real_mind::{BlanketEnforcedResident, SensoryPacket};

/// Pluggable 3.25M+ parameter pure-integer `AgentMindV2` resident implementing `DialogueResident`.
#[derive(Clone, Debug)]
pub struct RealMindDialogueResident {
    resident_id: u32,
    pub mind: BlanketEnforcedResident,
    /// Dynamic mapping from heard physical token hash (`u32`) -> internal vocab ID (`16..240`).
    sym_to_vocab: BTreeMap<u32, u16>,
    /// Inverse mapping from internal vocab ID -> heard acoustic surface symbol (strictly learned!).
    vocab_to_sym: BTreeMap<u16, String>,
    next_vocab_id: u16,
    /// Online E-Prop learning rate (Q12) during awake ostensive teaching turns.
    online_lr_q12: i32,
    /// Observed target sequence length (excluding EOS), learned purely from heard utterances.
    observed_seq_len: usize,
    /// Aggregate non-privileged telemetry counters.
    sleep_cycles: u64,
    episodes_consolidated: usize,
    teaching_turns: usize,
    /// Persistent pure-integer `KBank` concept library + `#281` Zeigarnik tension queue.
    kbank: KBank,
}

impl RealMindDialogueResident {
    /// Construct a fresh tabula-rasa 3.25M-param `RealMindDialogueResident` (`DEFAULT_VERIFIED`).
    pub fn new(resident_id: u32, seed: u64) -> Self {
        Self::with_config(resident_id, MindConfig::default_verified(seed))
    }

    /// Construct with an explicit pure-integer `MindConfig` (e.g., `default_verified` or `scale_16m`).
    pub fn with_config(resident_id: u32, cfg: MindConfig) -> Self {
        let mind = BlanketEnforcedResident::new(resident_id, cfg, 10_000_000_000);
        Self {
            resident_id,
            mind,
            sym_to_vocab: BTreeMap::new(),
            vocab_to_sym: BTreeMap::new(),
            next_vocab_id: 16,
            online_lr_q12: 1536,
            observed_seq_len: 0,
            sleep_cycles: 0,
            episodes_consolidated: 0,
            teaching_turns: 0,
            kbank: KBank::new(),
        }
    }

    /// Reconstruct from verified `WMIND01` checkpoint parts.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_checkpoint_parts(
        resident_id: u32,
        mind: BlanketEnforcedResident,
        sym_to_vocab: BTreeMap<u32, u16>,
        vocab_to_sym: BTreeMap<u16, String>,
        next_vocab_id: u16,
        online_lr_q12: i32,
        observed_seq_len: usize,
        sleep_cycles: u64,
        episodes_consolidated: usize,
        teaching_turns: usize,
        kbank: KBank,
    ) -> Self {
        Self {
            resident_id,
            mind,
            sym_to_vocab,
            vocab_to_sym,
            next_vocab_id,
            online_lr_q12,
            observed_seq_len,
            sleep_cycles,
            episodes_consolidated,
            teaching_turns,
            kbank,
        }
    }

    pub fn save_wmind_bytes(&self, name: &str) -> Vec<u8> {
        encode_wmind_bytes(self, name)
    }

    pub fn load_wmind_bytes(bytes: &[u8]) -> Result<(Self, String), String> {
        decode_wmind_bytes(bytes)
    }

    pub fn save_wmind_file(&self, path: impl AsRef<Path>, name: &str) -> Result<(), String> {
        save_wmind_to_path(self, path, name)
    }

    pub fn load_wmind_file(path: impl AsRef<Path>) -> Result<(Self, String), String> {
        load_wmind_from_path(path)
    }

    pub fn kbank(&self) -> &KBank {
        &self.kbank
    }

    pub fn kbank_mut(&mut self) -> &mut KBank {
        &mut self.kbank
    }

    pub fn observed_seq_len(&self) -> usize {
        self.observed_seq_len
    }

    pub fn vocab_symbols(&self) -> Vec<(u16, String)> {
        self.vocab_to_sym
            .iter()
            .map(|(&k, v)| (k, v.clone()))
            .collect()
    }

    pub fn sleep_cycles(&self) -> u64 {
        self.sleep_cycles
    }

    pub fn episodes_consolidated(&self) -> usize {
        self.episodes_consolidated
    }

    pub(crate) fn resident_id_raw(&self) -> u32 {
        self.resident_id
    }

    pub(crate) fn sym_to_vocab_ref(&self) -> &BTreeMap<u32, u16> {
        &self.sym_to_vocab
    }

    pub(crate) fn vocab_to_sym_ref(&self) -> &BTreeMap<u16, String> {
        &self.vocab_to_sym
    }

    pub(crate) fn next_vocab_id_raw(&self) -> u16 {
        self.next_vocab_id
    }

    pub(crate) fn online_lr_q12_raw(&self) -> i32 {
        self.online_lr_q12
    }

    pub fn accounting(&self) -> MindAccounting {
        self.mind.accounting()
    }

    pub fn heard_vocab_size(&self) -> usize {
        self.vocab_to_sym.len()
    }

    pub fn teaching_turns(&self) -> usize {
        self.teaching_turns
    }

    /// Attach or detach a direct pure-integer `MoeLayerDispatcher` (e.g., Apple M4 Metal / Vulkan
    /// `RealMindGpuResident`) onto the underlying 3.25M-param `BlanketEnforcedResident` so awake
    /// forward ticks, Online E-Prop updates, and Sleep BPTT run with zero duplicate CPU MoE work!
    pub fn set_moe_dispatcher(&mut self, dispatcher: Option<Box<dyn MoeLayerDispatcher>>) {
        self.mind.set_moe_dispatcher(dispatcher);
    }

    pub fn take_moe_dispatcher(&mut self) -> Option<Box<dyn MoeLayerDispatcher>> {
        self.mind.take_moe_dispatcher()
    }

    pub fn has_moe_dispatcher(&self) -> bool {
        self.mind.has_moe_dispatcher()
    }

    /// Intern a physically heard acoustic token into the resident's dynamic `16..240` vocab range.
    fn intern_heard_token(&mut self, token: &PhonemeToken) -> Option<u16> {
        if let Some(&vid) = self.sym_to_vocab.get(&token.token_id) {
            return Some(vid);
        }
        if self.next_vocab_id >= 240 {
            return None;
        }
        let vid = self.next_vocab_id;
        self.next_vocab_id += 1;
        self.sym_to_vocab.insert(token.token_id, vid);
        self.vocab_to_sym.insert(vid, token.symbol.clone());
        Some(vid)
    }

    /// Convert strictly permitted `PhysicalSensoryTurn` channels into 2 sequential pure-integer
    /// `SensoryPacket` ticks for the 3.25M-param SSM+MoE backbone (ZERO labels, ZERO floats!).
    fn encode_sensory_turn(&self, turn: &PhysicalSensoryTurn) -> [SensoryPacket; 2] {
        let mut ray_features = [0i16; SENSORY_RAY_DIM];
        let mut pointing_coords = [0i16; SENSORY_POINT_DIM];

        if let Some(ref p) = turn.perceived_pointing {
            // Dual-LOS verified physical surface signature `[i16; 8]`: project cleanly into 32
            // retinal ray channels centered around ambient midpoint `512` (Q12 dynamic range).
            for band in 0..8 {
                let centered = (p.target_signature[band] as i32 - 512) * 4;
                let base_val = clamp_i16(centered.clamp(-3600, 3600));
                for sub in 0..4 {
                    ray_features[band * 4 + sub] = base_val;
                }
            }
            pointing_coords[0] = clamp_i16((p.target_relative_mm.x / 32).clamp(-512, 512));
            pointing_coords[1] = clamp_i16((p.target_relative_mm.y / 32).clamp(-512, 512));
            pointing_coords[2] = clamp_i16((p.target_relative_mm.z / 32).clamp(-512, 512));
            pointing_coords[3] = clamp_i16(((p.speaker_to_target_mm / 32) as i32).clamp(-512, 512));
        } else if !turn.visible_objects.is_empty() {
            // No specific pointed referent perceived: gentle ambient average of visible objects.
            let n = turn.visible_objects.len() as i32;
            for band in 0..8 {
                let mut acc = 0i32;
                for obj in &turn.visible_objects {
                    acc += obj.signature[band] as i32 - 512;
                }
                let avg = clamp_i16(((acc / n) * 2).clamp(-2400, 2400));
                for sub in 0..4 {
                    ray_features[band * 4 + sub] = avg;
                }
            }
        } else {
            // Complete visual occlusion (opaque stone wall): flat uniform wall contrast!
            for v in &mut ray_features {
                *v = -1200;
            }
        }

        let mut proprio0 = [0i16; SENSORY_PROPRIO_DIM];
        proprio0[0] = -256; // tick 0 phase
        proprio0[1] = if turn.perceived_pointing.is_some() { 256 } else { -256 };
        proprio0[2] = if turn.acoustic_arrival.received_tokens.is_empty() {
            -256
        } else {
            256
        };
        proprio0[3] = clamp_i16((turn.self_pose.position_mm.x / 8).clamp(-2048, 2048));
        proprio0[4] = clamp_i16((turn.self_pose.position_mm.y / 8).clamp(-2048, 2048));
        proprio0[5] = clamp_i16((turn.self_pose.position_mm.z / 8).clamp(-2048, 2048));

        let mut proprio1 = proprio0;
        proprio1[0] = 256; // tick 1 phase

        let pkt0 = SensoryPacket {
            ray_features,
            pointing_coords,
            acoustic_tokens: [0u16; MAX_UTT_LEN],
            acoustic_len: 0,
            proprioception: proprio0,
            grid_patch: [0i16; SENSORY_GRID_DIM],
            grid_len: 0,
        };
        let pkt1 = SensoryPacket {
            ray_features,
            pointing_coords,
            acoustic_tokens: [0u16; MAX_UTT_LEN],
            acoustic_len: 0,
            proprioception: proprio1,
            grid_patch: [0i16; SENSORY_GRID_DIM],
            grid_len: 0,
        };
        [pkt0, pkt1]
    }

    fn max_affordable_tokens(available_mj: u64) -> usize {
        if available_mj <= UTTERANCE_INIT_HEAT_MJ {
            return 0;
        }
        let per_tok = TOKEN_ARTICULATION_HEAT_MJ + DEFAULT_TOKEN_INTENSITY_MJ as u64;
        ((available_mj - UTTERANCE_INIT_HEAT_MJ) / per_tok).min(MAX_UTTERANCE_TOKENS as u64)
            as usize
    }

    /// Free-running zero-update autoregressive decode through the full 3.25M-param backbone,
    /// translating ONLY internal vocab IDs that were physically heard into `PhonemeToken`s.
    fn decode_learned_tokens(
        &mut self,
        packets: &[SensoryPacket],
        max_tokens: usize,
    ) -> Vec<PhonemeToken> {
        if self.vocab_to_sym.is_empty() || max_tokens == 0 || self.observed_seq_len == 0 {
            return Vec::new();
        }
        let decode_steps = (self.observed_seq_len + 1).min(MAX_UTT_LEN).min(max_tokens + 1);
        let dummy_targets = vec![TOK_EOS; decode_steps];
        // Strict eval mode: online_lr_q12 = 0, record_for_sleep = false, free-running decode!
        let out = self
            .mind
            .run_utterance_episode(packets, TOK_BOS, &dummy_targets, 0, false);

        let mut emitted = Vec::new();
        for &vid in &out.predicted_tokens {
            if vid == TOK_EOS {
                break;
            }
            if let Some(sym) = self.vocab_to_sym.get(&vid) {
                emitted.push(PhonemeToken::from_symbol(
                    sym.clone(),
                    DEFAULT_TOKEN_INTENSITY_MJ,
                    0,
                ));
                if emitted.len() >= max_tokens {
                    break;
                }
            }
        }
        emitted
    }
}

impl DialogueResident for RealMindDialogueResident {
    fn resident_id(&self) -> u32 {
        self.resident_id
    }

    fn observe_and_respond(&mut self, sensory_turn: &PhysicalSensoryTurn) -> ResidentResponse {
        let heard = &sensory_turn.acoustic_arrival.received_tokens;
        let pointing = sensory_turn.perceived_pointing.as_ref();

        // Physically silent & unpointed turn -> stay silent (zero telepathy).
        if heard.is_empty() && pointing.is_none() {
            return ResidentResponse::default();
        }

        let packets = self.encode_sensory_turn(sensory_turn);
        let budget_tokens = Self::max_affordable_tokens(sensory_turn.self_available_mj).min(8);

        let mut point_dir = None;
        let mut look_dir = None;
        if let Some(p) = pointing {
            let dir = Dir3Q14::from_delta(
                p.target_relative_mm.x as i64,
                p.target_relative_mm.y as i64,
                p.target_relative_mm.z as i64,
            );
            point_dir = dir;
            look_dir = dir;
        }

        if !heard.is_empty() {
            // Awake ostensive learning turn: intern physically heard words and update the
            // 3.25M-param pure-integer backbone via Online E-Prop + record episodic trace!
            let mut target_vids = Vec::with_capacity(heard.len().min(MAX_UTT_LEN - 1) + 1);
            for recv in heard.iter().take(MAX_UTT_LEN - 1) {
                if let Some(vid) = self.intern_heard_token(&recv.token) {
                    target_vids.push(vid);
                }
            }
            if !target_vids.is_empty() {
                if target_vids.len() > self.observed_seq_len {
                    self.observed_seq_len = target_vids.len();
                }
                target_vids.push(TOK_EOS);
                let lr = if self.teaching_turns < 64 {
                    self.online_lr_q12
                } else {
                    (self.online_lr_q12 * 2) / 3
                };
                let _ = self
                    .mind
                    .run_utterance_episode(&packets, TOK_BOS, &target_vids, lr, true);
                self.teaching_turns += 1;
            }
        }

        // Emit learned compositional sequence strictly from the 3.25M-param decoder!
        let utterance_tokens = if budget_tokens > 0 && pointing.is_some() {
            self.decode_learned_tokens(&packets, budget_tokens)
        } else if budget_tokens > 0 && !heard.is_empty() {
            // Heard speech without pointing (e.g. behind visual-occluding stone wall):
            // decode from the occluded sensory packet (cannot ground unseen visual attributes!).
            self.decode_learned_tokens(&packets, budget_tokens)
        } else {
            Vec::new()
        };

        ResidentResponse {
            utterance_tokens,
            point_dir,
            move_delta_mm: Vec3Mm::default(),
            look_dir,
        }
    }

    fn sleep_consolidate(&mut self, ticks: u32) -> SleepConsolidationReport {
        let epochs = ticks.clamp(1, 16);
        let n_ep = self.mind.memory.replay_episodes.len();
        let batch = n_ep.clamp(1, 48);
        let max_ep = n_ep.clamp(1, 288);
        let mut total_replayed = 0usize;
        for ep in 0..epochs {
            let lr = if ep < 2 {
                4
            } else if ep < 4 {
                3
            } else {
                2
            };
            let rep = self.mind.sleep_bptt_epoch(lr, batch, max_ep);
            total_replayed += rep.episodes_replayed;
        }
        if !self.kbank.tensions.is_empty() {
            let _ = self.kbank.idle_micro_incubate(Some(&mut self.mind), 360);
        }
        self.sleep_cycles += 1;
        self.episodes_consolidated += total_replayed;
        SleepConsolidationReport {
            resident_id: self.resident_id,
            sleep_ticks: epochs,
            episodes_replayed: total_replayed,
            associations_consolidated: self.mind.memory.occupied_episodic
                + self.mind.memory.occupied_semantic,
            prototype_clusters: self.mind.memory.occupied_semantic,
        }
    }

    fn observable_telemetry(&self) -> ResidentObservableTelemetry {
        ResidentObservableTelemetry {
            sleep_cycles: self.sleep_cycles,
            episodes_consolidated: self.episodes_consolidated,
            learned_associations_count: self.mind.memory.occupied_episodic
                + self.mind.memory.occupied_semantic,
        }
    }
}
