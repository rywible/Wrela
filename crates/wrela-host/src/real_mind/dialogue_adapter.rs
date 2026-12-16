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
    decode_wmind_bytes, encode_wmind02_bytes, encode_wmind03_bytes, encode_wmind_bytes,
    load_wmind_from_path, save_wmind02_to_path, save_wmind03_to_path, save_wmind_to_path,
    Wmind02PackMode,
};
use crate::real_mind::grounding_world::{TOK_BOS, TOK_EOS};
use crate::real_mind::kbank_mcts::KBank;
use crate::real_mind::{BlanketEnforcedResident, SensoryPacket};

/// Fixed non-output control tokens (`< 16`, never mapped in `vocab_to_sym`):
/// - `TOK_EOS_QA = 10`: shared end-of-reply token for spoken conversational Q&A (prevents 1-word
///   Q&A termination from polluting `TOK_EOS` at step 1 of multi-word silent ostensive naming!).
/// - `BOS_QA_REPLY = 13`: shared conversational-reply BOS token whenever a spoken prompt is present
///   (all spoken query types share `BOS_QA_REPLY` and differentiate strictly via `encode_acoustic_tokens`!).
/// - `TOK_SILENT_NAME = 14`: active when pointing/observing with no spoken question.
/// - `TOK_OOV = 15`: used strictly during read-only non-echo conversational queries so unknown
///   prompt words never mutate `sym_to_vocab`/`vocab_to_sym` and are physically impossible to echo.
const TOK_EOS_QA: u16 = 10;
const BOS_QA_REPLY: u16 = 13;
const TOK_SILENT_NAME: u16 = 14;
const TOK_OOV: u16 = 15;

/// Explicit separation between ostensive naming/teaching turns and strict zero-update non-echo
/// conversational query turns (`#441` / `bb2b60a0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DialogueTurnMode {
    /// Classic ostensive teaching turn: physically heard words update weights via Online E-Prop.
    OstensiveTeach,
    /// Strict non-echo conversational query turn: ZERO weight updates, ZERO vocab interning,
    /// ZERO replay-buffer mutation; physically heard prompt tokens are encoded read-only through
    /// `PureIntBackbone::encode_acoustic_tokens` and answered strictly from learned weights.
    NonEchoQuery,
}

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
    /// Explicit turn mode gating whether `observe_and_respond` updates weights or runs strict
    /// zero-update non-echo conversational decoding.
    turn_mode: DialogueTurnMode,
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
            turn_mode: DialogueTurnMode::OstensiveTeach,
        }
    }

    /// Reconstruct from verified `WMIND01` checkpoint parts.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_checkpoint_parts(
        resident_id: u32,
        mut mind: BlanketEnforcedResident,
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
        mind.kbank = kbank;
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
            turn_mode: DialogueTurnMode::OstensiveTeach,
        }
    }

    /// Return the resident's current conversational turn mode (`OstensiveTeach` vs `NonEchoQuery`).
    pub fn turn_mode(&self) -> DialogueTurnMode {
        self.turn_mode
    }

    /// Explicitly switch between ostensive teaching mode and strict zero-update non-echo
    /// conversational query mode (`#441`).
    pub fn set_turn_mode(&mut self, mode: DialogueTurnMode) {
        self.turn_mode = mode;
    }

    pub fn save_wmind_bytes(&self, name: &str) -> Vec<u8> {
        encode_wmind_bytes(self, name)
    }

    pub fn save_wmind02_bytes(&self, name: &str, mode: Wmind02PackMode) -> Vec<u8> {
        encode_wmind02_bytes(self, name, mode)
    }

    pub fn save_wmind03_bytes(&self, name: &str, mode: Wmind02PackMode) -> Vec<u8> {
        encode_wmind03_bytes(self, name, mode)
    }

    pub fn load_wmind_bytes(bytes: &[u8]) -> Result<(Self, String), String> {
        decode_wmind_bytes(bytes)
    }

    pub fn save_wmind_file(&self, path: impl AsRef<Path>, name: &str) -> Result<(), String> {
        save_wmind_to_path(self, path, name)
    }

    pub fn save_wmind02_file(
        &self,
        path: impl AsRef<Path>,
        name: &str,
        mode: Wmind02PackMode,
    ) -> Result<(), String> {
        save_wmind02_to_path(self, path, name, mode)
    }

    pub fn save_wmind03_file(
        &self,
        path: impl AsRef<Path>,
        name: &str,
        mode: Wmind02PackMode,
    ) -> Result<(), String> {
        save_wmind03_to_path(self, path, name, mode)
    }

    pub fn load_wmind_file(path: impl AsRef<Path>) -> Result<(Self, String), String> {
        load_wmind_from_path(path)
    }

    pub fn kbank(&self) -> &KBank {
        &self.mind.kbank
    }

    pub fn kbank_mut(&mut self) -> &mut KBank {
        &mut self.mind.kbank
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

    /// Intern a physically heard acoustic token into the resident's dynamic `16..200` vocab range
    /// (leaving `200..216` for learned chess outcomes and `216..256` for Loop A policy/value tokens!).
    fn intern_heard_token(&mut self, token: &PhonemeToken) -> Option<u16> {
        if let Some(&vid) = self.sym_to_vocab.get(&token.token_id) {
            return Some(vid);
        }
        if self.next_vocab_id >= super::literacy_chess::TOK_CHESS_ILLEGAL {
            return None;
        }
        let vid = self.next_vocab_id;
        self.next_vocab_id += 1;
        self.sym_to_vocab.insert(token.token_id, vid);
        self.vocab_to_sym.insert(vid, token.symbol.clone());
        Some(vid)
    }

    /// Convert strictly permitted `PhysicalSensoryTurn` channels (plus optional heard prompt token
    /// IDs for the Compositional Sequence Language Encoder) into 2 sequential pure-integer
    /// `SensoryPacket` ticks for the 3.25M/22.57M SSM+MoE backbone (ZERO labels, ZERO floats!).
    fn encode_sensory_turn_with_prompt(
        &self,
        turn: &PhysicalSensoryTurn,
        prompt_vids: &[u16],
    ) -> [SensoryPacket; 2] {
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
        proprio0[2] = if !prompt_vids.is_empty() {
            1024
        } else {
            -1024
        };
        proprio0[3] = clamp_i16((turn.self_pose.position_mm.x / 8).clamp(-2048, 2048));
        proprio0[4] = clamp_i16((turn.self_pose.position_mm.y / 8).clamp(-2048, 2048));
        proprio0[5] = clamp_i16((turn.self_pose.position_mm.z / 8).clamp(-2048, 2048));
        // Strictly private `BlanketScope` self-state channels:
        // [6]: resident's own active KBank concept count & latest compiled micro-op signature
        // [7]: resident's own visual clarity (`+1024` pointed LOS, `0` ambient, `-1024` occluded)
        proprio0[6] = if self.mind.kbank.concepts.is_empty() {
            -1024
        } else {
            let n_c = self.mind.kbank.concepts.len().min(4) as i32;
            let op_sig = self
                .mind
                .kbank
                .concepts
                .last()
                .and_then(|c| c.ops.first())
                .map(|op| (op.tag() as i32 & 31) * 16)
                .unwrap_or(0);
            clamp_i16((n_c * 384 + op_sig).clamp(-2048, 2048))
        };
        proprio0[7] = if turn.perceived_pointing.is_some() {
            1024
        } else if !turn.visible_objects.is_empty() {
            0
        } else {
            -1024
        };

        let mut acoustic_tokens = [0u16; MAX_UTT_LEN];
        let acoustic_len = if prompt_vids.is_empty() {
            // Silent ostensive naming / silent pointing cue (`TOK_SILENT_NAME` repeated 4x to
            // match S4 decay steady-state amplitude inside `encode_acoustic_tokens`).
            for slot in acoustic_tokens.iter_mut().take(4) {
                *slot = TOK_SILENT_NAME;
            }
            4usize
        } else if prompt_vids.len() == 1 {
            // Repeat single-token conversational query 4x so `encode_acoustic_tokens` reaches
            // full S4 steady-state SNR against the 32-dim retinal ray projection!
            for slot in acoustic_tokens.iter_mut().take(4) {
                *slot = prompt_vids[0];
            }
            4usize
        } else {
            let n = prompt_vids.len().min(MAX_UTT_LEN);
            for (i, &vid) in prompt_vids.iter().take(n).enumerate() {
                acoustic_tokens[i] = vid;
            }
            n
        };

        let mut proprio1 = proprio0;
        proprio1[0] = 256; // tick 1 phase

        let pkt0 = SensoryPacket {
            ray_features,
            pointing_coords,
            acoustic_tokens,
            acoustic_len: acoustic_len as u8,
            proprioception: proprio0,
            grid_patch: [0i16; SENSORY_GRID_DIM],
            grid_len: 0,
        };
        let pkt1 = SensoryPacket {
            ray_features,
            pointing_coords,
            acoustic_tokens,
            acoustic_len: acoustic_len as u8,
            proprioception: proprio1,
            grid_patch: [0i16; SENSORY_GRID_DIM],
            grid_len: 0,
        };
        [pkt0, pkt1]
    }

    /// Read-only mapping of physically received acoustic tokens into existing learned vocab IDs
    /// (`TOK_OOV = 15` for any unheard symbol — ZERO mutation to `sym_to_vocab`/`vocab_to_sym`!).
    fn lookup_prompt_vids_readonly(&self, turn: &PhysicalSensoryTurn) -> Vec<u16> {
        turn.acoustic_arrival
            .received_tokens
            .iter()
            .take(MAX_UTT_LEN)
            .map(|recv| {
                self.sym_to_vocab
                    .get(&recv.token.token_id)
                    .copied()
                    .unwrap_or(TOK_OOV)
            })
            .collect()
    }

    /// Strict zero-weight-update, zero-vocab-mutation non-echo conversational query turn (`#441`):
    /// encodes any physically heard prompt tokens read-only through `PureIntBackbone::encode_acoustic_tokens`
    /// alongside dual-LOS vision, spatial proprioception, and private `KBank` state, then decodes
    /// strictly from learned weights (`online_lr_q12 = 0`, `record_for_sleep = false`)!
    pub fn observe_non_echo_query(&mut self, sensory_turn: &PhysicalSensoryTurn) -> ResidentResponse {
        let heard = &sensory_turn.acoustic_arrival.received_tokens;
        let pointing = sensory_turn.perceived_pointing.as_ref();
        if heard.is_empty() && pointing.is_none() {
            return ResidentResponse::default();
        }
        let prompt_vids = self.lookup_prompt_vids_readonly(sensory_turn);
        let packets = self.encode_sensory_turn_with_prompt(sensory_turn, &prompt_vids);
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

        let bos = if prompt_vids.is_empty() {
            TOK_BOS
        } else {
            BOS_QA_REPLY
        };
        let utterance_tokens = if budget_tokens > 0 {
            self.decode_learned_tokens(&packets, bos, budget_tokens)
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

    /// Explicit grounded Q&A / corrective-feedback teaching turn (`#441`):
    /// feeds physically heard question tokens in `sensory_turn` into the backbone's acoustic
    /// sequence encoder (`SensoryPacket.acoustic_tokens`), and updates the 3.25M/22.57M backbone
    /// via Online E-Prop + episodic replay to output the distinct grounded `target_reply_tokens`
    /// (NEVER training the resident to echo the question!).
    pub fn train_grounded_qa_turn(
        &mut self,
        sensory_turn: &PhysicalSensoryTurn,
        target_reply_tokens: &[PhonemeToken],
    ) -> ResidentResponse {
        let heard = &sensory_turn.acoustic_arrival.received_tokens;
        let mut prompt_vids = Vec::with_capacity(heard.len().min(MAX_UTT_LEN));
        for recv in heard.iter().take(MAX_UTT_LEN) {
            if let Some(vid) = self.intern_heard_token(&recv.token) {
                prompt_vids.push(vid);
            }
        }

        let mut target_vids = Vec::with_capacity(target_reply_tokens.len().min(MAX_UTT_LEN - 1) + 1);
        for tok in target_reply_tokens.iter().take(MAX_UTT_LEN - 1) {
            if let Some(vid) = self.intern_heard_token(tok) {
                target_vids.push(vid);
            }
        }

        let packets = self.encode_sensory_turn_with_prompt(sensory_turn, &prompt_vids);
        if !target_vids.is_empty() {
            if target_vids.len() > self.observed_seq_len {
                self.observed_seq_len = target_vids.len();
            }
            let eos = if prompt_vids.is_empty() {
                TOK_EOS
            } else {
                TOK_EOS_QA
            };
            target_vids.push(eos);
            let lr = if self.teaching_turns < 96 {
                self.online_lr_q12
            } else {
                (self.online_lr_q12 * 2) / 3
            };
            let bos = if prompt_vids.is_empty() {
                TOK_BOS
            } else {
                BOS_QA_REPLY
            };
            let _ = self
                .mind
                .run_utterance_episode(&packets, bos, &target_vids, lr, true);
            self.teaching_turns += 1;
        }

        self.observe_non_echo_query(sensory_turn)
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
        bos_token: u16,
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
            .run_utterance_episode(packets, bos_token, &dummy_targets, 0, false);

        let mut emitted = Vec::new();
        for &vid in &out.predicted_tokens {
            if vid == TOK_EOS || (bos_token == BOS_QA_REPLY && vid == TOK_EOS_QA) {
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

        // Strict non-echo query mode OR silent pointing query: ZERO weight updates, ZERO vocab
        // interning, ZERO replay mutation!
        if self.turn_mode == DialogueTurnMode::NonEchoQuery || heard.is_empty() {
            return self.observe_non_echo_query(sensory_turn);
        }

        let packets = self.encode_sensory_turn_with_prompt(sensory_turn, &[]);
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

        // Awake ostensive naming turn: intern physically heard object-label tokens and update
        // the 3.25M/22.57M pure-integer backbone via Online E-Prop + record episodic trace!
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

        // Emit learned compositional sequence strictly from the 3.25M/22.57M decoder!
        let utterance_tokens = if budget_tokens > 0 {
            self.decode_learned_tokens(&packets, TOK_BOS, budget_tokens)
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
        // 1. Run `#281` Zeigarnik idle micro-incubation BEFORE Sleep ParAD BPTT so any newly
        //    discovered KBank abstractions immediately queue distillation `ReplayEpisode`s into
        //    `self.mind.memory` and get consolidated into the main SSM+MoE backbone weights!
        if !self.mind.kbank.tensions.is_empty() {
            let _ = self.mind.idle_micro_incubate(960);
        }
        let n_ep = self.mind.memory.replay_episodes.len();
        let batch = n_ep.clamp(1, 48);
        let max_ep = n_ep.clamp(1, 512);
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
