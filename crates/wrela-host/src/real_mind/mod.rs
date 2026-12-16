//! Real Non-Stub `AgentMindV2` (AC2/AC4) Pure-Integer Cognitive Backbone inside strict `BlanketScope`.
//!
//! Architecture summary:
//! - Multi-layer Ordered Selective Integer SSM (S4-bounded `0 <= A_q15 <= 32700`) +
//!   Top-2 Sparse Conway-Sloane `2*E8`-Quantized MoE (`16..48` experts per layer, `i8` codes +
//!   `u16` block scales, zero floats!).
//! - Multi-thousand-slot content-addressed Episodic (`4,096` slots) & consolidated Semantic
//!   (`512` prototypes) Memory indexed by learned dense integer projections + SimHash buckets.
//! - Multi-token Compositional Sequence Language Encoder/Decoder (`vocab = 256`, up to 16 tokens).
//! - Learned 2D Spatial Operator Head (`8x8` multi-color grids, zero hardcoded transforms).
//! - Real Online E-Prop (awake eligibility-trace weight updates) + Real Sleep Integer-Muon /
//!   ParAD BPTT (multi-tick reverse-mode backpropagation over replayed episodic traces).
//! - Strict `BlanketScope`: every resident owns private state and interacts ONLY through
//!   `SensoryPacket` -> `ActuatorPacket`, paying physical energy (`mJ`) per forward/update step.

pub mod autonomous_experiment;
pub mod backbone;
pub mod byte_latent;
pub mod causal_discovery;
pub mod checkpoint;
pub mod dialogue_adapter;
pub mod embodied_life;
pub mod episodic_memory;
pub mod eprop_bptt;
pub mod evoi_mill;
pub mod grounding_world;
pub mod kbank_mcts;
pub mod literacy_chess;
pub mod neural_mill;
pub mod spatial_reasoning;

pub use autonomous_experiment::{
    prefix_child, AutonomousLearnerReport, CommitmentPlan, ExpEpisode, ExpTickObs,
    GenericBellmanEvoiPlanner, LearnedObsChannelModel, PlannerBeliefState, PlannerDecision,
    VisiblePriceSpec, EXP_MAX_EXPLORE_DEPTH, EXP_MAX_OBS_BINS, EXP_MAX_USAGE, EXP_NUM_ACTIONS,
    EXP_NUM_CLUSTERS, EXP_PREFIX_NODES, EXP_SENSOR_CHANNELS,
};
pub use backbone::{
    decode_2e8_shell_index, is_valid_2e8_point, quantize_2e8_shell_index, quantize_e8_block,
    s4_decay_q15, sigmoid_q15, softmax_ce_q12, BackboneTickTrace, DecodeSeqTrace, DetRng,
    E8Expert, E8QuantizedMatrix, MindAccounting, MindConfig, MoeLayerDispatcher, MoeTop2Result,
    PureIntBackbone, SpatialGridTrace, E8_SHELL_CODEBOOK_MAX, GRID_CELLS, GRID_COLORS, GRID_SIDE,
    MAX_UTT_LEN, MOTOR_DIM, Q12_ONE, Q15_ONE, S4_DECAY_MAX_Q15, SENSORY_FLAT_DIM,
    SENSORY_GRID_DIM, SENSORY_POINT_DIM, SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
pub use byte_latent::{
    autoregressive_byte_ce_q12, byte_probs_and_entropy_q12, has_byte_repeat_cycle,
    surprise_homeostatic_gain_q12, sym_shr_q12, BennaFusiCascade4, ByteGenerationOutcome,
    ByteLatentAccounting, ByteLatentBackbone, ByteLatentConfig, ByteSequenceReport,
    BENNA_FUSI_SHIFTS, BENNA_FUSI_TIERS, BPTT_MINI_WINDOW, BYTE_ETX, BYTE_STX, BYTE_US,
    BYTE_VOCAB, DEFAULT_BYTE_CONTEXT, DEFAULT_THETA_CHUNK_Q12, DELTANET_KV_DIM, FAST_CONV_DIM,
    FAST_CONV_IN_DIM, FAST_CONV_TAPS, LISTENER_CLARITY_TAU_Q12, MAX_BYTE_CONTEXT,
};
pub use checkpoint::{
    decode_wmind_bytes, encode_wmind02_bytes, encode_wmind03_bytes, encode_wmind04_bytes,
    encode_wmind_bytes, load_wmind_from_path, save_wmind02_to_path, save_wmind03_to_path,
    save_wmind04_to_path, save_wmind_to_path, Wmind02PackMode, WMIND02_MAGIC, WMIND03_MAGIC,
    WMIND04_MAGIC, WMIND_MAGIC,
};
pub use dialogue_adapter::{DialogueTurnMode, RealMindDialogueResident};
pub use embodied_life::{
    encode_ostensive_sensory_flat, encode_visual_grid_sensory_flat, frame_embodied_dialogue_bytes,
    frame_embodied_prompt_bytes, ingest_sensorium_event, query_embodied_byte_reply,
    run_circadian_sleep_day, CircadianSleepReport, EmbodiedLifeJournal, EmbodiedSensoriumError,
    EmbodiedSensoriumEvent, JournalEpisode, SensoriumIngestReceipt, SensoriumSourceTag,
    MAX_JOURNAL_EPISODES, SEALED_EVAL_ZONE_ID,
};
pub use kbank_mcts::{
    apply_grid_program, backbone_loop_a_prior_and_value, compute_weighted_sleep_compile,
    deliberate_reducibility_gated, deliberate_spatial_puct_mcts, deliberate_unified_puct_mcts,
    demo_structural_signature, discover_valley_conjectures_into_kbank,
    distill_conjecture_awake_and_queue_sleep, encode_loop_a_packets,
    estimate_epistemic_gap_and_sys1, eval_program_on_demos, extract_demo_symbols,
    record_spatial_distillation_episodes, sig_similarity_q12, CompetingHypothesis,
    ComputeWeightedSleepEntry, ComputeWeightedSleepReport, ConjectureDomain, ConjectureState,
    CoreOp, CounterexampleRecord, DeliberationOutcome, EpistemicGapEstimate,
    GatedDeliberationOutcome, KBank, KBankConcept, ReducibilityGateConfig,
    UnifiedValleyConjectureEngine, UnresolvedTension, BOS_LOOP_A_POLICY, BOS_LOOP_A_VALUE,
    DEFAULT_CONJECTURE_FUEL, KBANK_MAX_CONCEPTS, KBANK_MAX_COUNTEREXAMPLES,
    KBANK_MAX_HYPOTHESES, KBANK_MAX_TENSIONS, LOOP_A_TOK_BASE, LOOP_A_VAL_BASE, MCTS_MAX_DEPTH,
    NUM_POLICY_SLOTS,
};
pub use literacy_chess::{
    choose_learned_chess_move, encode_chess_move_packets, encode_reading_context_packet,
    eval_reading_language_model, predict_chess_move_probs_q12, query_reading_non_echo,
    socratic_multi_draft_critique, train_chess_move_step, train_reading_language_model,
    train_reading_qa_pair, ChessMoveObservation, MorphemePredLang, PhysicalChessFeedback,
    ReadingEvalReport, SocraticCritiqueOutcome, BOS_CHESS_LEGALITY, BOS_READING_LM, BOS_READING_QA,
    TOK_CHESS_ILLEGAL, TOK_CHESS_LEGAL_CAPTURE, TOK_CHESS_LEGAL_QUIET,
};
pub use episodic_memory::{
    EpisodicSemanticMemory, MemorySlot, ReplayEpisode, ReplayTarget, ReplayTick,
};
pub use eprop_bptt::{
    energy_mj_from_work, integer_muon_update_i16, online_eprop_spatial_step,
    online_eprop_spatial_step_with_dispatcher, online_eprop_utterance_step,
    online_eprop_utterance_step_with_dispatcher, run_sleep_bptt_epoch,
    run_sleep_bptt_epoch_with_dispatcher, EPropEligibility, SleepBpttState, SleepEpochReport,
};
pub use evoi_mill::{
    bayes_update_q12, compute_probe_evoi_q8, decode_physical_scroll,
    encode_diagnostic_procedure_scroll, encode_old_answer_only_scroll, encode_scrambled_scroll,
    estimate_walk_energy_mj, max_action_value_q8, mill_obs_to_sensory_packet,
    run_fresh_zero_mind_successor, run_mill_epistemic_episode, summarize_successor_competence,
    walk_env, AlgorithmicMillCalibration, CandidateProbe, DecodedScroll, EpistemicPolicyKind,
    MillActorEnv, MillPolicyEpisodeReport, PermittedSiteMap, SiteActionPermissions,
    SuccessorVisitReport, WaveScrollCondition, MILL_BASELINE_CLASSIFICATION,
};
pub use grounding_world::{
    grid_to_sensory_packet, puzzle_demo_packets, sample_spatial_puzzle, sample_sprite_grid,
    Composition, CompositionalGroundingWorld, SpatialPuzzle, SpatialRule, ALL_SPATIAL_RULES,
    NUM_ACTIONS, NUM_COLORS, NUM_SHAPES, TOK_BOS, TOK_EOS,
};
pub use neural_mill::{
    adapt_site_wiring_via_online_eprop, encode_neural_invert_scroll, encode_neural_mill_packet,
    encode_neural_old_answer_scroll, encode_neural_procedure_scroll,
    encode_neural_shuffled_procedure_scroll, neural_compute_probe_evoi_q8, neural_perceive_obs,
    neural_predict_next_obs_entropy_q12, neural_predict_slot_probs_q12,
    neural_realized_prediction_loss_q12, neural_visit1_site_acquaintance,
    quantize_obs_sensory_tokens, run_neural_fresh_successor,
    run_neural_fresh_successor_with_options, run_neural_mill_episode,
    subset_softmax_and_entropy_q12, train_neural_mill_mind, NeuralMillEpisodeReport,
    NeuralMillPerception, NeuralMillPolicy, NeuralMillTrainingReport, NeuralSuccessorReport,
    BOS_CLASSIFY_STATE, BOS_PREDICT_ACTION_SLOT, BOS_PREDICT_NEXT_OBS, BOS_PREDICT_PROBE_MI,
    NEURAL_MILL_CLASSIFICATION, TOK_HEALTH_LOW_FLOW, TOK_HEALTH_OUT_OF_RANGE, TOK_HEALTH_RESTORED,
    TOK_HYD_REGIME_HIGH, TOK_HYD_REGIME_LOW, TOK_HYD_UNINFORMATIVE, TOK_MI_INVASIVE_ACTUATION,
    TOK_MI_NONINVASIVE, TOK_MI_ZERO, TOK_SLOT_0, TOK_SLOT_1,
};
pub use causal_discovery::{
    choose_action_from_forecasts, decode_latent_valley_scroll, encode_latent_valley_scroll,
    encode_valley_sensory_packet, encode_valley_sensory_packet_with_latent,
    encode_valley_sensory_packet_with_triple_latent, entropy_bits_q12, expected_net_work_q12,
    nll_bits_q12, outcome_class_from_rpm, predict_agent_mind_v2_with_latent_probs_q12,
    predict_agent_mind_v2_with_triple_latent_probs_q12, predict_existing_agent_mind_v2_probs_q12,
    train_agent_mind_v2_with_latent_on_valley, train_agent_mind_v2_with_triple_latent_on_valley,
    train_existing_agent_mind_v2_on_valley, CausalInterventionReport, DiscoveredLatentState,
    DiscoverySearchReport, FixedHistoryPredictor, FixedHistoryState, LatentDiscoveryModel,
    LatentOp, PermittedSensorTick, ReactivePredictor, SensorEpisode, SensorTransition,
    SequentialDiscoveryReport, SequentialLatentDiscoveryModel, SequentialLatentState,
    TripleDiscoveryReport, TripleLatentDiscoveryModel, TripleLatentState, ValleyColdCheckpoint,
    BOS_VALLEY_FORECAST, CMD_DRAW_SLATE, CMD_GATE_PULSE, CMD_INSCRIBE_SCROLL, CMD_LIGHTS_OUT,
    CMD_MOVE_TOKEN, CMD_READ_SCROLL, CMD_REST, ENERGY_PRICE_G_PER_MJ, OUTCOME_CLASSES,
    SENSOR_CHANNELS, VALLEY_OUTCOME_TOKENS,
};
pub use spatial_reasoning::{
    compositional_demo_packets, eval_compositional_spatial_episode, sample_compositional_puzzle,
    sample_input_for_task, sample_split_sprite_grid, CompositionalPuzzle,
    CompositionalSpatialOutcome, CompositionalTask, PrimitiveOp,
};

/// Strict Markov-blanket sensory input crossing world -> resident.
/// Contains ONLY physical visual ray features, pointing coordinates, physical acoustic tokens,
/// proprioception, and visual 2D grid patches — NEVER privileged world object/rule IDs!
#[derive(Clone, Copy, Debug)]
pub struct SensoryPacket {
    pub ray_features: [i16; SENSORY_RAY_DIM],
    pub pointing_coords: [i16; SENSORY_POINT_DIM],
    pub acoustic_tokens: [u16; MAX_UTT_LEN],
    pub acoustic_len: u8,
    pub proprioception: [i16; SENSORY_PROPRIO_DIM],
    pub grid_patch: [i16; SENSORY_GRID_DIM],
    pub grid_len: u8,
}

impl Default for SensoryPacket {
    fn default() -> Self {
        Self {
            ray_features: [0i16; SENSORY_RAY_DIM],
            pointing_coords: [0i16; SENSORY_POINT_DIM],
            acoustic_tokens: [0u16; MAX_UTT_LEN],
            acoustic_len: 0,
            proprioception: [0i16; SENSORY_PROPRIO_DIM],
            grid_patch: [0i16; SENSORY_GRID_DIM],
            grid_len: 0,
        }
    }
}

impl SensoryPacket {
    /// Pack sensory channels into flat Q12 integer vector `[i32; SENSORY_FLAT_DIM]`.
    pub fn flatten_q12(&self) -> [i32; SENSORY_FLAT_DIM] {
        let mut out = [0i32; SENSORY_FLAT_DIM];
        let mut idx = 0usize;
        for &v in &self.ray_features {
            out[idx] = v as i32;
            idx += 1;
        }
        for &v in &self.pointing_coords {
            out[idx] = v as i32;
            idx += 1;
        }
        for &v in &self.proprioception {
            out[idx] = v as i32;
            idx += 1;
        }
        for &v in &self.grid_patch {
            out[idx] = v as i32;
            idx += 1;
        }
        out
    }

    pub fn acoustic_slice(&self) -> &[u16] {
        let n = (self.acoustic_len as usize).min(MAX_UTT_LEN);
        &self.acoustic_tokens[..n]
    }
}

/// Strict Markov-blanket actuator output crossing resident -> world.
#[derive(Clone, Copy, Debug)]
pub struct ActuatorPacket {
    pub utterance_tokens: [u16; MAX_UTT_LEN],
    pub utterance_len: u8,
    pub motor_cmd: [i16; MOTOR_DIM],
    pub grid_pred: [u8; GRID_CELLS],
    pub energy_spent_mj: u32,
}

/// Exact integer metrics returned from one utterance episode (train or eval).
#[derive(Clone, Debug)]
pub struct UtteranceEpisodeOutcome {
    pub mean_loss_q12: i32,
    pub predicted_tokens: Vec<u16>,
    pub token_hits: usize,
    pub token_total: usize,
    pub exact_attr_hits: usize, // exact match on [color, shape, action]
    pub exact_full_match: bool,
    pub visual_pair_match: bool, // exact match on [color, shape] (visual-only attributes!)
    pub color_match: bool,
    pub shape_match: bool,
    pub action_match: bool,
    pub energy_spent_mj: u32,
}

/// Exact integer metrics returned from one 2D spatial grid episode (train or eval).
#[derive(Clone, Debug)]
pub struct SpatialEpisodeOutcome {
    pub mean_cell_loss_q12: i32,
    pub pred_grid: [u8; GRID_CELLS],
    pub cell_hits: usize,
    pub cell_total: usize,
    pub fg_hits: usize,
    pub fg_total: usize,
    pub exact_grid_match: bool,
    pub energy_spent_mj: u32,
}

/// Resident cognitive agent strictly encapsulated behind `BlanketScope`.
/// Owns zero references to world internals; all I/O flows exclusively through `SensoryPacket`
/// and `ActuatorPacket`, with physical energy (`mJ`) deducted on every forward/update/sleep step.
pub struct BlanketEnforcedResident {
    pub resident_id: u32,
    pub backbone: PureIntBackbone,
    pub memory: EpisodicSemanticMemory,
    pub elig: EPropEligibility,
    pub bptt: SleepBpttState,
    /// Unified private Loop A <-> Loop B `KBank` concept library, competing hypotheses,
    /// counterexamples, and `#281` Zeigarnik tension queue owned directly by `AgentMindV2`!
    pub kbank: KBank,
    /// Optional Wave 3 Tokenizer-Free 4-Rate Byte-Latent Cortical Backbone (`@fast/@med/@slow/@deep`).
    pub byte_latent: Option<ByteLatentBackbone>,
    /// Resident's private embodied autobiographical journal (SOLE input to circadian sleep!).
    pub life_journal: EmbodiedLifeJournal,
    pub energy_budget_mj: u64,
    pub total_energy_spent_mj: u64,
    pub awake_ticks: u64,
    pub sleep_epochs: u64,
    moe_dispatcher: Option<Box<dyn MoeLayerDispatcher>>,
}

impl Clone for BlanketEnforcedResident {
    fn clone(&self) -> Self {
        Self {
            resident_id: self.resident_id,
            backbone: self.backbone.clone(),
            memory: self.memory.clone(),
            elig: self.elig.clone(),
            bptt: self.bptt.clone(),
            kbank: self.kbank.clone(),
            byte_latent: self.byte_latent.clone(),
            life_journal: self.life_journal.clone(),
            energy_budget_mj: self.energy_budget_mj,
            total_energy_spent_mj: self.total_energy_spent_mj,
            awake_ticks: self.awake_ticks,
            sleep_epochs: self.sleep_epochs,
            // Hardware dispatchers hold per-resident GPU resources and are intentionally not cloned.
            moe_dispatcher: None,
        }
    }
}

impl std::fmt::Debug for BlanketEnforcedResident {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlanketEnforcedResident")
            .field("resident_id", &self.resident_id)
            .field("energy_budget_mj", &self.energy_budget_mj)
            .field("total_energy_spent_mj", &self.total_energy_spent_mj)
            .field("awake_ticks", &self.awake_ticks)
            .field("sleep_epochs", &self.sleep_epochs)
            .field("has_moe_dispatcher", &self.moe_dispatcher.is_some())
            .finish()
    }
}

impl BlanketEnforcedResident {
    pub fn new(resident_id: u32, cfg: MindConfig, energy_budget_mj: u64) -> Self {
        let backbone = PureIntBackbone::new(cfg);
        let memory = EpisodicSemanticMemory::new(
            cfg.mem_key_dim,
            cfg.d_model,
            cfg.mem_slots,
            cfg.semantic_slots,
            1024,
            cfg.seed ^ ((resident_id as u64).wrapping_mul(0x9e37_79b9)),
        );
        let elig = EPropEligibility::new(cfg.d_model, cfg.num_layers);
        let bptt = SleepBpttState::new(&backbone);
        Self {
            resident_id,
            backbone,
            memory,
            elig,
            bptt,
            kbank: KBank::new(),
            byte_latent: None,
            life_journal: EmbodiedLifeJournal::default(),
            energy_budget_mj,
            total_energy_spent_mj: 0,
            awake_ticks: 0,
            sleep_epochs: 0,
            moe_dispatcher: None,
        }
    }

    /// Reconstruct a `BlanketEnforcedResident` bit-exact from verified `WMIND01` checkpoint parts.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        resident_id: u32,
        backbone: PureIntBackbone,
        memory: EpisodicSemanticMemory,
        elig: EPropEligibility,
        bptt: SleepBpttState,
        kbank: KBank,
        energy_budget_mj: u64,
        total_energy_spent_mj: u64,
        awake_ticks: u64,
        sleep_epochs: u64,
    ) -> Self {
        Self {
            resident_id,
            backbone,
            memory,
            elig,
            bptt,
            kbank,
            byte_latent: None,
            life_journal: EmbodiedLifeJournal::default(),
            energy_budget_mj,
            total_energy_spent_mj,
            awake_ticks,
            sleep_epochs,
            moe_dispatcher: None,
        }
    }

    /// Attach or initialize the Wave 3 tokenizer-free 4-rate `ByteLatentBackbone` on this resident.
    pub fn enable_byte_latent(&mut self, cfg: ByteLatentConfig) {
        self.byte_latent = Some(ByteLatentBackbone::new(cfg));
    }

    /// Attach or detach a direct pure-integer `MoeLayerDispatcher` (e.g., `wrela-gpu::mind_gpu`)
    /// so Top-2 `2*E8` MoE layers execute directly without duplicate CPU matvecs!
    pub fn set_moe_dispatcher(&mut self, dispatcher: Option<Box<dyn MoeLayerDispatcher>>) {
        self.moe_dispatcher = dispatcher;
    }

    pub fn take_moe_dispatcher(&mut self) -> Option<Box<dyn MoeLayerDispatcher>> {
        self.moe_dispatcher.take()
    }

    pub fn has_moe_dispatcher(&self) -> bool {
        self.moe_dispatcher.is_some()
    }

    pub fn moe_dispatcher(&self) -> Option<&(dyn MoeLayerDispatcher + 'static)> {
        self.moe_dispatcher.as_deref()
    }

    pub fn moe_dispatcher_mut(&mut self) -> Option<&mut (dyn MoeLayerDispatcher + 'static)> {
        self.moe_dispatcher.as_deref_mut()
    }

    pub fn accounting(&self) -> MindAccounting {
        self.backbone
            .accounting(self.memory.episodic_slots.len(), self.memory.semantic_slots.len())
    }

    pub fn energy_remaining_mj(&self) -> u64 {
        self.energy_budget_mj.saturating_sub(self.total_energy_spent_mj)
    }

    fn charge_energy(&mut self, mj: u32) {
        self.total_energy_spent_mj = self.total_energy_spent_mj.saturating_add(mj as u64);
    }

    /// Reset recurrent SSM states and forward eligibility traces at the start of an episode.
    pub fn begin_episode(&mut self) {
        self.backbone.reset_recurrent_state();
        self.elig.reset();
    }

    /// Execute one awake cognitive tick strictly from a `SensoryPacket`.
    pub fn observe_tick(&mut self, sensory: &SensoryPacket) -> (ActuatorPacket, BackboneTickTrace) {
        let flat = sensory.flatten_q12();
        let acoustic = sensory.acoustic_slice();
        let memory = &mut self.memory;
        let dispatcher = self.moe_dispatcher.as_deref_mut();
        let trace = self.backbone.forward_tick_with_memory_and_dispatcher(
            flat,
            acoustic,
            |q| memory.retrieve(q),
            dispatcher,
        );
        self.elig.update_from_trace(&trace);
        let (motor_cmd, m_macs) = self.backbone.predict_motor(&trace.latent_h);
        let mj = energy_mj_from_work(trace.macs + m_macs, 0);
        self.charge_energy(mj);
        self.awake_ticks += 1;

        let act = ActuatorPacket {
            utterance_tokens: [0u16; MAX_UTT_LEN],
            utterance_len: 0,
            motor_cmd,
            grid_pred: [0u8; GRID_CELLS],
            energy_spent_mj: mj,
        };
        (act, trace)
    }

    /// Run a complete multi-tick compositional utterance episode (Gate A).
    /// - If `online_lr_q12 > 0` and `target_tokens.is_some()`, applies **Online E-Prop**
    ///   weight updates and writes the experienced trace into `EpisodicSemanticMemory`.
    /// - If `online_lr_q12 == 0` (evaluation mode!), runs **free-running autoregressive decoding**
    ///   with ZERO weight updates and ZERO episodic writes!
    pub fn run_utterance_episode(
        &mut self,
        packets: &[SensoryPacket],
        bos_token: u16,
        target_tokens: &[u16],
        online_lr_q12: i32,
        record_for_sleep: bool,
    ) -> UtteranceEpisodeOutcome {
        self.begin_episode();
        let mut total_mj = 0u32;
        let mut replay_ticks = Vec::with_capacity(packets.len());
        let mut last_trace = None;

        for pkt in packets {
            let (act, tr) = self.observe_tick(pkt);
            total_mj = total_mj.saturating_add(act.energy_spent_mj);
            if record_for_sleep {
                replay_ticks.push(ReplayTick {
                    flat_sensory: tr.flat_sensory,
                    acoustic_tokens: tr.acoustic_tokens.clone(),
                });
            }
            last_trace = Some(tr);
        }
        let tr = last_trace.expect("episode must have at least 1 sensory packet");

        // During training, teacher-forced decoding feeds previous physical acoustic token;
        // during held-out evaluation (`online_lr_q12 == 0`), free-running greedy autoregressive decoding!
        let teacher = if online_lr_q12 > 0 {
            Some(target_tokens)
        } else {
            None
        };
        let word_drop_seed = if online_lr_q12 > 0 {
            Some(
                self.awake_ticks
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(self.resident_id as u64),
            )
        } else {
            None
        };
        let dec = self.backbone.decode_utterance(
            &tr.latent_h,
            bos_token,
            target_tokens.len(),
            teacher,
            word_drop_seed,
        );
        let dec_mj = energy_mj_from_work(dec.macs, 0);
        self.charge_energy(dec_mj);
        total_mj = total_mj.saturating_add(dec_mj);

        let v = self.backbone.cfg.vocab_size;
        let steps = dec.logits_per_step.len().min(target_tokens.len());
        let (mean_loss_q12, token_hits) = if online_lr_q12 > 0 {
            let (loss, hits, _, ep_mj) = online_eprop_utterance_step_with_dispatcher(
                &mut self.backbone,
                &mut self.elig,
                &tr,
                &dec,
                target_tokens,
                online_lr_q12,
                self.moe_dispatcher.as_deref_mut(),
            );
            self.charge_energy(ep_mj);
            total_mj = total_mj.saturating_add(ep_mj);
            (loss, hits)
        } else {
            let mut loss_sum = 0i32;
            let mut hits = 0usize;
            let mut grad_tmp = vec![0i32; v];
            for s in 0..steps {
                let tgt = (target_tokens[s] as usize) % v;
                loss_sum += softmax_ce_q12(&dec.logits_per_step[s], tgt, &mut grad_tmp);
                if dec.predicted_tokens[s] as usize == tgt {
                    hits += 1;
                }
            }
            (loss_sum / (steps.max(1) as i32), hits)
        };

        // Store dense (key, value) episodic memory trace & replay episode on awake interaction
        if record_for_sleep {
            let (k, val, kv_macs) = self.backbone.project_mem_kv(&tr.latent_h);
            let kv_mj = energy_mj_from_work(kv_macs, 0);
            self.charge_energy(kv_mj);
            total_mj = total_mj.saturating_add(kv_mj);
            self.memory
                .write_episodic(&k, &val, mean_loss_q12, self.awake_ticks);
            self.memory.record_replay_episode(ReplayEpisode {
                ticks: replay_ticks,
                target: ReplayTarget::Utterance {
                    bos_token,
                    target_tokens: target_tokens.to_vec(),
                },
                salience_q12: mean_loss_q12,
                stored_tick: self.awake_ticks,
            });
        }

        let color_match = steps >= 1 && dec.predicted_tokens[0] == target_tokens[0];
        let shape_match = steps >= 2 && dec.predicted_tokens[1] == target_tokens[1];
        let action_match = steps >= 3 && dec.predicted_tokens[2] == target_tokens[2];
        let exact_attr_hits = (color_match as usize) + (shape_match as usize) + (action_match as usize);
        let visual_pair_match = color_match && shape_match;
        let exact_full_match = color_match && shape_match && action_match;

        UtteranceEpisodeOutcome {
            mean_loss_q12,
            predicted_tokens: dec.predicted_tokens,
            token_hits,
            token_total: steps,
            exact_attr_hits,
            exact_full_match,
            visual_pair_match,
            color_match,
            shape_match,
            action_match,
            energy_spent_mj: total_mj,
        }
    }

    /// Run a complete multi-step 2D spatial transformation episode (Gate B).
    /// - `demo_packets`: 4 sequential demonstration `SensoryPacket`s `(in_1, out_1, in_2, out_2)`.
    /// - `observed_query_grid`: strictly what the resident perceives through its visual sensor
    ///   (zeroed out in the blind-occluded control!).
    /// - `target_grid`: ground-truth transformed `8x8` grid used for loss/accuracy (and online
    ///   E-Prop update strictly when `online_lr_q12 > 0`).
    pub fn run_spatial_episode(
        &mut self,
        demo_packets: &[SensoryPacket],
        observed_query_grid: &[u8; GRID_CELLS],
        target_grid: &[u8; GRID_CELLS],
        online_lr_q12: i32,
        record_for_sleep: bool,
    ) -> SpatialEpisodeOutcome {
        self.begin_episode();
        let mut total_mj = 0u32;
        let mut replay_ticks = Vec::with_capacity(demo_packets.len());
        let mut last_trace = None;

        for pkt in demo_packets {
            let (act, tr) = self.observe_tick(pkt);
            total_mj = total_mj.saturating_add(act.energy_spent_mj);
            if record_for_sleep {
                replay_ticks.push(ReplayTick {
                    flat_sensory: tr.flat_sensory,
                    acoustic_tokens: tr.acoustic_tokens.clone(),
                });
            }
            last_trace = Some(tr);
        }
        let tr = last_trace.expect("spatial episode must have demonstration packets");

        let gtr = self.backbone.predict_spatial_grid_with_routing(
            &tr.latent_h,
            observed_query_grid,
            online_lr_q12 > 0,
        );
        let g_mj = energy_mj_from_work(gtr.macs, 0);
        self.charge_energy(g_mj);
        total_mj = total_mj.saturating_add(g_mj);

        let (mean_cell_loss_q12, cell_hits) = if online_lr_q12 > 0 {
            let (loss, hits, _, ep_mj) = online_eprop_spatial_step_with_dispatcher(
                &mut self.backbone,
                &mut self.elig,
                &tr,
                &gtr,
                target_grid,
                online_lr_q12,
                self.moe_dispatcher.as_deref_mut(),
            );
            self.charge_energy(ep_mj);
            total_mj = total_mj.saturating_add(ep_mj);
            (loss, hits)
        } else {
            let mut loss_sum = 0i32;
            let mut hits = 0usize;
            let mut grad_c = [0i32; GRID_COLORS];
            for dst in 0..GRID_CELLS {
                let base = dst * GRID_COLORS;
                let tgt = (target_grid[dst] as usize).min(GRID_COLORS - 1);
                loss_sum += softmax_ce_q12(&gtr.logits_q12[base..base + GRID_COLORS], tgt, &mut grad_c);
                if gtr.pred_grid[dst] as usize == tgt {
                    hits += 1;
                }
            }
            (loss_sum / (GRID_CELLS as i32), hits)
        };

        if record_for_sleep {
            let (k, val, kv_macs) = self.backbone.project_mem_kv(&tr.latent_h);
            let kv_mj = energy_mj_from_work(kv_macs, 0);
            self.charge_energy(kv_mj);
            total_mj = total_mj.saturating_add(kv_mj);
            self.memory
                .write_episodic(&k, &val, mean_cell_loss_q12, self.awake_ticks);
            self.memory.record_replay_episode(ReplayEpisode {
                ticks: replay_ticks,
                target: ReplayTarget::SpatialGrid {
                    query_grid: *observed_query_grid,
                    target_grid: *target_grid,
                },
                salience_q12: mean_cell_loss_q12,
                stored_tick: self.awake_ticks,
            });
        }

        let mut fg_hits = 0usize;
        let mut fg_total = 0usize;
        for i in 0..GRID_CELLS {
            if target_grid[i] != 0 {
                fg_total += 1;
                if gtr.pred_grid[i] == target_grid[i] {
                    fg_hits += 1;
                }
            }
        }

        SpatialEpisodeOutcome {
            mean_cell_loss_q12,
            pred_grid: gtr.pred_grid,
            cell_hits,
            cell_total: GRID_CELLS,
            fg_hits,
            fg_total,
            exact_grid_match: cell_hits == GRID_CELLS,
            energy_spent_mj: total_mj,
        }
    }

    /// Execute one Sleep Integer-Muon / ParAD BPTT epoch strictly over the resident's own
    /// replayed episodic memory traces.
    pub fn sleep_bptt_epoch(
        &mut self,
        lr_q12: i32,
        batch_size: usize,
        max_episodes: usize,
    ) -> SleepEpochReport {
        let rep = run_sleep_bptt_epoch_with_dispatcher(
            &mut self.backbone,
            &mut self.memory,
            &mut self.bptt,
            lr_q12,
            batch_size,
            max_episodes,
            self.moe_dispatcher.as_deref_mut(),
        );
        self.charge_energy(rep.energy_mj);
        self.sleep_epochs += 1;
        rep
    }

    pub fn state_hash(&self) -> u64 {
        self.backbone.state_hash()
    }

    /// Run one `#281` Zeigarnik idle micro-incubation step directly on this `AgentMindV2`'s
    /// unified `KBank`, compiling verified abstractions, queuing sleep distillation episodes
    /// into `self.memory`, and actively forgetting resolved working-memory tensions!
    pub fn idle_micro_incubate(&mut self, budget_rollouts: usize) -> bool {
        let mut kb = std::mem::take(&mut self.kbank);
        let solved = kb.idle_micro_incubate(Some(self), budget_rollouts);
        self.kbank = kb;
        solved
    }

    /// Run unified Loop A PUCT-MCTS deliberation using this `AgentMindV2`'s own `KBank` and
    /// optionally its main SSM + Sparse `2*E8` MoE backbone for policy/value guidance!
    pub fn deliberate_spatial(
        &mut self,
        demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
        budget_rollouts: usize,
        use_kbank: bool,
        use_backbone_prior: bool,
    ) -> DeliberationOutcome {
        let kb = std::mem::take(&mut self.kbank);
        let out = deliberate_unified_puct_mcts(
            demos,
            &kb,
            Some(self),
            budget_rollouts,
            use_kbank,
            use_backbone_prior,
        );
        self.kbank = kb;
        out
    }
}
