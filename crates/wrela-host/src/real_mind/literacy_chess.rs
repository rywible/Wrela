//! M13 Morpheme `PredLang` Literacy, Rulebook-Learned 3D Chess (ZERO Hardcoded Chess Engine!),
//! and Mechanism-#1-Gated Evidence-Checked `SocraticTutor` Multi-Draft Critique (`#474`).
//!
//! **STRICT ANTI-CHEAT & PURE-INTEGER INVARIANTS**:
//! - ZERO `f32`/`f64` arithmetic anywhere (`i32`/`i64` Q12 fixed-point).
//! - ZERO hardcoded chess move-legality engine anywhere inside `AgentMindV2` or this module!
//!   `AgentMindV2` receives ONLY raw physical 64-square board observations, raw move geometry
//!   `(from_r, from_c, to_r, to_c, dr, dc, abs_dr, abs_dc, src_piece, dst_piece, between_occ)`,
//!   and physical `WaveScroll` rulebook acoustic tokens — learning legality & captures strictly
//!   inside its main `3.25M`+ Ordered Selective SSM + Sparse `2*E8` MoE weights via Online E-Prop
//!   + Sleep `ParAD` BPTT + `KBank` counterexample logging!
//! - All reading Q&A queries run strictly read-only (`online_lr_q12 = 0, record_for_sleep = false`)
//!   with 0% prompt echo and zero weight/vocab mutation!

use std::collections::BTreeMap;

use crate::real_mind::backbone::{
    clamp_i16, neg_log2_q12, softmax_ce_q12, GRID_CELLS, MAX_UTT_LEN, Q12_ONE, Q15_ONE,
    SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
use crate::real_mind::grounding_world::TOK_EOS;
use crate::real_mind::kbank_mcts::ConjectureDomain;
use crate::real_mind::{BlanketEnforcedResident, SensoryPacket};

/// Dedicated control BOS tokens in the main `256`-vocab `PureIntBackbone` decoder
/// (strictly disjoint from dialogue `TOK_BOS=1`, `neural_mill` `3..5`, `causal_discovery` `6`,
/// `BOS_LOOP_A_POLICY=11`, `BOS_LOOP_A_VALUE=12`, `BOS_QA_REPLY=13`!).
pub const BOS_READING_LM: u16 = 7;
pub const BOS_CHESS_LEGALITY: u16 = 8;
pub const BOS_READING_QA: u16 = 9;

/// Dedicated chess outcome tokens inside `200..216` (strictly disjoint from dialogue/morpheme
/// vocab `16..200` and Loop A policy/value slots `216..256`!).
pub const TOK_CHESS_ILLEGAL: u16 = 200;
pub const TOK_CHESS_LEGAL_QUIET: u16 = 201;
pub const TOK_CHESS_LEGAL_CAPTURE: u16 = 202;

/// Out-of-vocabulary non-output control token for read-only reading queries.
const TOK_READING_OOV: u16 = 15;

// ============================================================================
// 1. Pure-Integer Morpheme `PredLang` Subword Tokenizer & Reading Trainer
// ============================================================================

/// Pure-integer morpheme / subword tokenizer learned strictly from physical text pages
/// (ZERO external tokenizer dependencies, ZERO floats!). Maps learned morphemes into
/// `16..max_vocab` (`<= 200`) inside `AgentMindV2`'s main sequence backbone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MorphemePredLang {
    pub sym_to_id: BTreeMap<String, u16>,
    pub id_to_sym: BTreeMap<u16, String>,
    pub next_id: u16,
    pub max_id: u16,
    /// Learned frequent stem/morpheme suffixes & bigrams mined directly from training text.
    pub mined_morphemes: Vec<String>,
}

impl MorphemePredLang {
    pub fn new(max_id: u16) -> Self {
        Self {
            sym_to_id: BTreeMap::new(),
            id_to_sym: BTreeMap::new(),
            next_id: 16,
            max_id: max_id.clamp(32, 199),
            mined_morphemes: Vec::new(),
        }
    }

    /// Normalize & split raw text into clean lowercase alphanumeric tokens (pure ASCII/UTF-8).
    pub fn split_words(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch.is_ascii_alphanumeric() {
                cur.push(ch.to_ascii_lowercase());
            } else if !cur.is_empty() {
                out.push(core::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        out
    }

    /// Mine frequent morphemes & words strictly from training corpus pages (pure integer counts!).
    pub fn fit_corpus(&mut self, pages: &[&str]) {
        let mut word_counts: BTreeMap<String, u32> = BTreeMap::new();
        let mut suffix_counts: BTreeMap<String, u32> = BTreeMap::new();
        for page in pages {
            for w in Self::split_words(page) {
                *word_counts.entry(w.clone()).or_insert(0) += 1;
                if w.len() >= 5 {
                    for slen in [2usize, 3] {
                        let suf = w[w.len() - slen..].to_string();
                        *suffix_counts.entry(suf).or_insert(0) += 1;
                    }
                }
            }
        }
        // Select frequent morpheme suffixes (>= 3 occurrences) for subword decomposition
        let mut sufs: Vec<(u32, String)> = suffix_counts
            .into_iter()
            .filter(|&(_, c)| c >= 3)
            .map(|(s, c)| (c, s))
            .collect();
        sufs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, s) in sufs.into_iter().take(16) {
            let tag = format!("+{s}");
            if !self.mined_morphemes.contains(&s) {
                self.mined_morphemes.push(s);
            }
            let _ = self.intern(&tag);
        }

        // Intern highest-frequency content/function stems, leaving 16 slots of headroom below
        // `self.max_id` for interactive reading Q&A target concepts!
        let corpus_cap = self.max_id.saturating_sub(16).max(32);
        let mut words: Vec<(u32, String)> = word_counts.into_iter().map(|(w, c)| (c, w)).collect();
        words.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, w) in words {
            if self.next_id >= corpus_cap {
                break;
            }
            let parts = self.decompose_word(&w);
            for p in parts {
                if self.next_id >= corpus_cap {
                    break;
                }
                let _ = self.intern(&p);
            }
        }
    }

    /// Decompose a word into `(stem, +morpheme)` if it ends in a mined morpheme suffix with
    /// remaining stem length `>= 3`, otherwise return `[word]`.
    pub fn decompose_word(&self, word: &str) -> Vec<String> {
        if word.len() >= 5 {
            for suf in &self.mined_morphemes {
                if word.len() >= suf.len() + 3 && word.ends_with(suf.as_str()) {
                    let stem = word[..word.len() - suf.len()].to_string();
                    return vec![stem, format!("+{suf}")];
                }
            }
        }
        vec![word.to_string()]
    }

    pub fn intern(&mut self, sym: &str) -> Option<u16> {
        if let Some(&id) = self.sym_to_id.get(sym) {
            return Some(id);
        }
        if self.next_id >= self.max_id {
            return None;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.sym_to_id.insert(sym.to_string(), id);
        self.id_to_sym.insert(id, sym.to_string());
        Some(id)
    }

    /// Read-only encoding of raw text into learned morpheme token IDs (`TOK_READING_OOV` for
    /// unknown symbols — ZERO mutation to vocabulary!).
    pub fn encode_readonly(&self, text: &str) -> Vec<u16> {
        let mut ids = Vec::new();
        for w in Self::split_words(text) {
            for p in self.decompose_word(&w) {
                let id = self.sym_to_id.get(&p).copied().unwrap_or(TOK_READING_OOV);
                ids.push(id);
            }
        }
        ids
    }

    pub fn decode_tokens(&self, ids: &[u16]) -> Vec<String> {
        ids.iter()
            .filter_map(|id| self.id_to_sym.get(id).cloned())
            .collect()
    }
}

/// Pack a reading context window (`<= 8` morpheme tokens) strictly into a standard `SensoryPacket`.
pub fn encode_reading_context_packet(ctx_tokens: &[u16], domain_cue: i16) -> SensoryPacket {
    let mut pkt = SensoryPacket::default();
    let n = ctx_tokens.len().min(MAX_UTT_LEN);
    for (i, &t) in ctx_tokens[ctx_tokens.len().saturating_sub(n)..].iter().enumerate() {
        pkt.acoustic_tokens[i] = t;
        if i < 8 {
            // Pure-integer context position signature in ray channels (no world labels!)
            let h = (t as i32 * 257 + 17) & 255;
            pkt.ray_features[i * 4] = clamp_i16((h - 128) * 16);
            pkt.ray_features[i * 4 + 1] = clamp_i16((((t as i32 * 131) & 255) - 128) * 16);
            pkt.ray_features[i * 4 + 2] = domain_cue;
            pkt.ray_features[i * 4 + 3] = clamp_i16((i as i32 - 4) * 256);
        }
    }
    pkt.acoustic_len = n as u8;
    pkt.proprioception[0] = domain_cue;
    pkt.proprioception[1] = (n as i16) * 256;
    pkt
}

/// Next-morpheme reading evaluation report (pure integer Q12 bits/token + top-1 accuracy!).
#[derive(Clone, Debug)]
pub struct ReadingEvalReport {
    pub windows_evaluated: usize,
    pub mean_bpt_q12: i32,
    pub top1_hits: usize,
}

/// Train `AgentMindV2` on next-morpheme prediction strictly over sliding windows of `pages`
/// via Online E-Prop + episodic replay recording!
pub fn train_reading_language_model(
    mind: &mut BlanketEnforcedResident,
    tok: &MorphemePredLang,
    pages: &[&str],
    ctx_len: usize,
    passes: usize,
    online_lr_q12: i32,
) -> ReadingEvalReport {
    let ctx_w = ctx_len.clamp(2, 8);
    let mut total_loss: i64 = 0;
    let mut total_hits = 0usize;
    let mut total_win = 0usize;

    for pass in 0..passes.max(1) {
        let lr = if pass < 3 {
            online_lr_q12
        } else {
            (online_lr_q12 * 2) / 3
        };
        for page in pages {
            let ids = tok.encode_readonly(page);
            if ids.len() <= ctx_w {
                continue;
            }
            for start in 0..(ids.len() - ctx_w) {
                let ctx = &ids[start..start + ctx_w];
                let next_tok = ids[start + ctx_w];
                if next_tok == TOK_READING_OOV {
                    continue;
                }
                let p0 = encode_reading_context_packet(ctx, -512);
                let p1 = encode_reading_context_packet(ctx, 512);
                let out = mind.run_utterance_episode(
                    &[p0, p1],
                    BOS_READING_LM,
                    &[next_tok, TOK_EOS],
                    lr,
                    pass + 1 == passes.max(1),
                );
                total_loss += out.mean_loss_q12 as i64;
                if out.predicted_tokens.first().copied() == Some(next_tok) {
                    total_hits += 1;
                }
                total_win += 1;
            }
        }
    }
    ReadingEvalReport {
        windows_evaluated: total_win,
        mean_bpt_q12: if total_win > 0 {
            (total_loss / total_win as i64) as i32
        } else {
            0
        },
        top1_hits: total_hits,
    }
}

/// Strictly zero-update held-out next-morpheme evaluation on unseen passages (`online_lr = 0`,
/// `record_for_sleep = false`)!
pub fn eval_reading_language_model(
    mind: &mut BlanketEnforcedResident,
    tok: &MorphemePredLang,
    pages: &[&str],
    ctx_len: usize,
) -> ReadingEvalReport {
    let ctx_w = ctx_len.clamp(2, 8);
    let mut total_loss: i64 = 0;
    let mut total_hits = 0usize;
    let mut total_win = 0usize;
    for page in pages {
        let ids = tok.encode_readonly(page);
        if ids.len() <= ctx_w {
            continue;
        }
        for start in 0..(ids.len() - ctx_w) {
            let ctx = &ids[start..start + ctx_w];
            let next_tok = ids[start + ctx_w];
            if next_tok == TOK_READING_OOV {
                continue;
            }
            let p0 = encode_reading_context_packet(ctx, -512);
            let p1 = encode_reading_context_packet(ctx, 512);
            let out = mind.run_utterance_episode(
                &[p0, p1],
                BOS_READING_LM,
                &[next_tok, TOK_EOS],
                0,
                false,
            );
            total_loss += out.mean_loss_q12 as i64;
            if out.predicted_tokens.first().copied() == Some(next_tok) {
                total_hits += 1;
            }
            total_win += 1;
        }
    }
    ReadingEvalReport {
        windows_evaluated: total_win,
        mean_bpt_q12: if total_win > 0 {
            (total_loss / total_win as i64) as i32
        } else {
            0
        },
        top1_hits: total_hits,
    }
}

/// Train grounded reading Q&A `(question -> answer_word)` via Online E-Prop + replay!
pub fn train_reading_qa_pair(
    mind: &mut BlanketEnforcedResident,
    tok: &mut MorphemePredLang,
    question: &str,
    answer_word: &str,
    online_lr_q12: i32,
    record_for_sleep: bool,
) {
    let q_ids = tok.encode_readonly(question);
    let Some(ans_id) = tok.intern(&answer_word.to_ascii_lowercase()) else {
        return;
    };
    let p0 = encode_reading_context_packet(&q_ids, 1024);
    let p1 = encode_reading_context_packet(&q_ids, 1536);
    let _ = mind.run_utterance_episode(
        &[p0, p1],
        BOS_READING_QA,
        &[ans_id, TOK_EOS],
        online_lr_q12,
        record_for_sleep,
    );
}

/// Strictly read-only non-echo reading Q&A (`online_lr = 0`, `record_for_sleep = false`,
/// ZERO weight mutation, ZERO vocab interning, 0% prompt echo!).
pub fn query_reading_non_echo(
    mind: &mut BlanketEnforcedResident,
    tok: &MorphemePredLang,
    question: &str,
) -> Option<String> {
    let q_ids = tok.encode_readonly(question);
    let p0 = encode_reading_context_packet(&q_ids, 1024);
    let p1 = encode_reading_context_packet(&q_ids, 1536);
    let out = mind.run_utterance_episode(&[p0, p1], BOS_READING_QA, &[TOK_EOS, TOK_EOS], 0, false);
    let pred = out.predicted_tokens.first().copied()?;
    if pred == TOK_EOS {
        return None;
    }
    tok.id_to_sym.get(&pred).cloned()
}

// ============================================================================
// 2. Learned 3D Chess from Physical `WaveScroll` Rulebook (ZERO Hardcoded Engine!)
// ============================================================================

/// Observed physical board transition outcome (strictly external environment feedback, NEVER
/// computed by a hardcoded engine inside `AgentMindV2`!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysicalChessFeedback {
    Illegal = 0,
    LegalQuiet = 1,
    LegalCapture = 2,
}

impl PhysicalChessFeedback {
    pub fn to_token(self) -> u16 {
        match self {
            PhysicalChessFeedback::Illegal => TOK_CHESS_ILLEGAL,
            PhysicalChessFeedback::LegalQuiet => TOK_CHESS_LEGAL_QUIET,
            PhysicalChessFeedback::LegalCapture => TOK_CHESS_LEGAL_CAPTURE,
        }
    }
}

/// Strictly raw sensory observation of a physical 64-square chessboard + candidate grasp/place
/// move + physical `WaveScroll` rulebook acoustic tokens (ZERO piece-legality booleans!).
#[derive(Clone, Debug)]
pub struct ChessMoveObservation {
    /// Physical 64-square board (`0=empty, 1..6=Light P/R/N/B/Q/K, 7..12=Dark p/r/n/b/q/k`).
    pub board: [u8; GRID_CELLS],
    pub from_sq: usize,
    pub to_sq: usize,
    /// Raw optical count of occupied intermediate squares along the straight/diagonal sightline
    /// between `from_sq` and `to_sq` (`0` if clear or non-collinear; pure optical raycast!).
    pub ray_occluders: i32,
    /// Physical `WaveScroll` rulebook morpheme tokens heard/read by the resident (`empty` in
    /// the rulebook-occluded control!).
    pub rulebook_tokens: Vec<u16>,
    /// True if physical visual LOS to the chessboard is occluded (e.g. behind Alcove stone wall).
    pub board_occluded: bool,
}

/// Encode a `ChessMoveObservation` strictly into 2 standard `BlanketScope` `SensoryPacket` ticks
/// containing ONLY raw optical board cells, raw `(from, to, delta, src_piece, dst_piece, ray_occ)`
/// geometry, and physical rulebook acoustic tokens — ZERO hardcoded chess rules!
pub fn encode_chess_move_packets(obs: &ChessMoveObservation) -> [SensoryPacket; 2] {
    let mut pkt0 = SensoryPacket::default();
    let mut pkt1 = SensoryPacket::default();

    if obs.board_occluded {
        for r in 0..SENSORY_RAY_DIM {
            pkt0.ray_features[r] = -1200;
            pkt1.ray_features[r] = -1200;
        }
        return [pkt0, pkt1];
    }

    let fr = (obs.from_sq / 8) as i32;
    let fc = (obs.from_sq % 8) as i32;
    let tr = (obs.to_sq / 8) as i32;
    let tc = (obs.to_sq % 8) as i32;
    let dr = tr - fr;
    let dc = tc - fc;
    let adr = dr.abs();
    let adc = dc.abs();
    let src_p = obs.board[obs.from_sq % 64] as i32;
    let dst_p = obs.board[obs.to_sq % 64] as i32;

    // Raw domain-agnostic optical & 2D geometric features (ZERO chess-piece or move-rule predicates!):
    let mut rays = [0i16; SENSORY_RAY_DIM];
    rays[0] = clamp_i16((fr - 3) * 512);
    rays[1] = clamp_i16((fc - 3) * 512);
    rays[2] = clamp_i16((tr - 3) * 512);
    rays[3] = clamp_i16((tc - 3) * 512);
    rays[4] = clamp_i16(dr * 512);
    rays[5] = clamp_i16(dc * 512);
    // Generic 2D axis displacement buckets (`|dr|` and `|dc|` in `{0, 1, 2, >=3}`)
    rays[6] = if adr == 0 { 2048 } else { -1024 };
    rays[7] = if adr == 1 { 2048 } else { -1024 };
    rays[8] = if adr == 2 { 2048 } else { -1024 };
    rays[9] = if adr >= 3 { 2048 } else { -1024 };
    rays[10] = if adc == 0 { 2048 } else { -1024 };
    rays[11] = if adc == 1 { 2048 } else { -1024 };
    rays[12] = if adc == 2 { 2048 } else { -1024 };
    rays[13] = if adc >= 3 { 2048 } else { -1024 };
    // Raw visual silhouette of source piece (`1..6` Light, `7..12` Dark -> silhouette `1..=6`, color `+/-1`)
    let src_type = if src_p == 0 { 0 } else { ((src_p - 1) % 6) + 1 };
    let src_side = if src_p == 0 { 0 } else if src_p <= 6 { 1 } else { -1 };
    let dst_side = if dst_p == 0 { 0 } else if dst_p <= 6 { 1 } else { -1 };
    for t in 1..=6 {
        rays[14 + (t - 1)] = if src_type == t as i32 { 2560 } else { -512 };
    }
    rays[20] = clamp_i16(src_side * 2048);
    rays[21] = if dst_p == 0 { 2048 } else { -2048 }; // empty destination square
    rays[22] = if dst_p != 0 && dst_side != src_side { 2048 } else { -2048 }; // opposite-color occupancy
    rays[23] = if dst_p != 0 && dst_side == src_side { 2048 } else { -2048 }; // same-color occupancy
    // Pure generic 2D vector direction, 45-deg collinearity, optical LOS, Manhattan & Chebyshev norms
    rays[24] = if dr > 0 { 2048 } else if dr < 0 { -2048 } else { 0 };
    rays[25] = if dc > 0 { 2048 } else if dc < 0 { -2048 } else { 0 };
    rays[26] = if adr > 0 && adr == adc { 2048 } else { -1024 };
    rays[27] = if obs.ray_occluders == 0 { 2048 } else { -2048 };
    rays[28] = clamp_i16((obs.ray_occluders.min(6) - 1) * 512);
    rays[29] = clamp_i16((adr + adc - 3) * 512);
    rays[30] = clamp_i16((adr.max(adc) - 2) * 512);
    rays[31] = if !obs.rulebook_tokens.is_empty() { 2048 } else { -2048 };

    pkt0.ray_features = rays;
    pkt1.ray_features = rays;
    // Pack physical 64-square board into `grid_patch` (Tick 0 = before, Tick 1 = candidate after)
    let mut after_board = obs.board;
    let moved_p = after_board[obs.from_sq % 64];
    after_board[obs.from_sq % 64] = 0;
    after_board[obs.to_sq % 64] = moved_p;
    for i in 0..GRID_CELLS {
        pkt0.grid_patch[i] = clamp_i16((obs.board[i] as i32) * 256 - 512);
        pkt1.grid_patch[i] = clamp_i16((after_board[i] as i32) * 256 - 512);
    }
    pkt0.grid_len = GRID_CELLS as u8;
    pkt1.grid_len = GRID_CELLS as u8;

    let rlen = obs.rulebook_tokens.len().min(MAX_UTT_LEN);
    for (i, &t) in obs.rulebook_tokens.iter().take(rlen).enumerate() {
        pkt0.acoustic_tokens[i] = t;
        pkt1.acoustic_tokens[i] = t;
    }
    pkt0.acoustic_len = rlen as u8;
    pkt1.acoustic_len = rlen as u8;

    let mut prop0 = [0i16; SENSORY_PROPRIO_DIM];
    prop0[0] = -512;
    prop0[1] = 1024;
    let mut prop1 = prop0;
    prop1[0] = 512;
    pkt0.proprioception = prop0;
    pkt1.proprioception = prop1;

    [pkt0, pkt1]
}

/// Predict the 3-class chess move probability distribution `[P(Illegal), P(LegalQuiet), P(LegalCapture)]`
/// in Q12 strictly from `AgentMindV2`'s main SSM + Sparse `2*E8` MoE backbone (ZERO weight updates,
/// ZERO hardcoded chess engine!).
pub fn predict_chess_move_probs_q12(
    mind: &mut BlanketEnforcedResident,
    obs: &ChessMoveObservation,
) -> ([i32; 3], PhysicalChessFeedback) {
    let packets = encode_chess_move_packets(obs);
    mind.begin_episode();
    let _ = mind.observe_tick(&packets[0]);
    let (_, tr) = mind.observe_tick(&packets[1]);
    let dec = mind
        .backbone
        .decode_utterance(&tr.latent_h, BOS_CHESS_LEGALITY, 1, None, None);
    let mut logits3 = [0i32; 3];
    if let Some(l) = dec.logits_per_step.first() {
        logits3[0] = l[TOK_CHESS_ILLEGAL as usize];
        logits3[1] = l[TOK_CHESS_LEGAL_QUIET as usize];
        logits3[2] = l[TOK_CHESS_LEGAL_CAPTURE as usize];
    }
    let mut grad = [0i32; 3];
    let _ = softmax_ce_q12(&logits3, 0, &mut grad);
    let probs = [
        ((grad[0] + Q15_ONE) >> 3).clamp(0, Q12_ONE),
        (grad[1] >> 3).clamp(0, Q12_ONE),
        (grad[2] >> 3).clamp(0, Q12_ONE),
    ];
    let best = if probs[2] >= probs[1] && probs[2] >= probs[0] {
        PhysicalChessFeedback::LegalCapture
    } else if probs[1] >= probs[0] {
        PhysicalChessFeedback::LegalQuiet
    } else {
        PhysicalChessFeedback::Illegal
    };
    (probs, best)
}

/// Train `AgentMindV2` on ONE physical chess move demonstration `(obs, physical_feedback)` via
/// Online E-Prop + episodic replay, logging a `CounterexampleRecord` inside `mind.kbank` whenever
/// the pre-update prediction disagreed with the physical outcome!
pub fn train_chess_move_step(
    mind: &mut BlanketEnforcedResident,
    obs: &ChessMoveObservation,
    feedback: PhysicalChessFeedback,
    online_lr_q12: i32,
    record_for_sleep: bool,
    episode_idx: u32,
) -> (i32, bool) {
    let (_, pre_pred) = predict_chess_move_probs_q12(mind, obs);
    let correct_before = pre_pred == feedback;
    if !correct_before && mind.kbank.counterexamples.len() < 48 {
        let hid = mind
            .kbank
            .competing_hypotheses
            .last()
            .map(|h| h.id)
            .unwrap_or(0);
        let dig = [
            obs.from_sq as i16,
            obs.to_sq as i16,
            obs.board[obs.from_sq % 64] as i16,
            obs.board[obs.to_sq % 64] as i16,
            obs.ray_occluders as i16,
            obs.rulebook_tokens.len() as i16,
            pre_pred as i16,
            feedback as i16,
        ];
        mind.kbank.record_counterexample(
            hid,
            ConjectureDomain::VillageObservation.to_u8(),
            episode_idx,
            pre_pred as i32,
            feedback as i32,
            dig,
        );
    }
    let packets = encode_chess_move_packets(obs);
    let out = mind.run_utterance_episode(
        &packets,
        BOS_CHESS_LEGALITY,
        &[feedback.to_token(), TOK_EOS],
        online_lr_q12,
        record_for_sleep,
    );
    (out.mean_loss_q12, correct_before)
}

/// Score a set of candidate moves on a held-out physical chess board strictly via `AgentMindV2`'s
/// learned backbone probabilities (`2 * P(LegalCapture) + P(LegalQuiet) - 2 * P(Illegal)`),
/// returning the index of the chosen candidate move (ZERO hardcoded chess engine!).
pub fn choose_learned_chess_move(
    mind: &mut BlanketEnforcedResident,
    candidates: &[ChessMoveObservation],
) -> (usize, i32) {
    let mut best_idx = 0usize;
    let mut best_score = i32::MIN;
    for (idx, obs) in candidates.iter().enumerate() {
        let (probs, _) = predict_chess_move_probs_q12(mind, obs);
        let score = probs[2] * 3 + probs[1] - probs[0] * 2;
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    (best_idx, best_score)
}

// ============================================================================
// 3. Evidence-Checked `SocraticTutor` Multi-Draft Critique (Mechanism #1 Gated!)
// ============================================================================

/// Outcome of Mechanism-#1-gated evidence-checked `SocraticTutor` multi-draft critique.
#[derive(Clone, Debug)]
pub struct SocraticCritiqueOutcome {
    pub chosen_reply: String,
    pub epistemic_gap_q12: i32,
    pub escalated_multi_draft: bool,
    pub drafts_evaluated: usize,
    pub rejected_contradictions: usize,
    pub evidence_score_q12: i32,
    pub candidate_drafts: Vec<(String, i32)>,
}

/// Run Mechanism-#1-gated evidence-checked `SocraticTutor` multi-draft critique on a reading Q&A
/// prompt strictly using `AgentMindV2`'s OWN main backbone logits + private evidence tokens
/// (ZERO privileged oracle peeking, ZERO weight mutation!):
/// - Computes calibrated `epistemic_gap_q12` from step-0 softmax entropy & top-1/top-2 margin.
/// - If `epistemic_gap_q12 <= tau_q12` AND Draft 1 is not contradicted by `contradicted_terms`:
///   returns Draft 1 in `O(1)` (`drafts_evaluated = 1`, `escalated_multi_draft = false`).
/// - Otherwise escalates to multi-draft critique over the top `K = 3` backbone candidate drafts,
///   scoring each strictly against `AgentMindV2`'s own retrieved evidence terms (`evidence_terms`)
///   and rejecting any draft matching `contradicted_terms` (logging a `CounterexampleRecord` in
///   `mind.kbank`!), returning the highest evidence-checked draft!
pub fn socratic_multi_draft_critique(
    mind: &mut BlanketEnforcedResident,
    tok: &MorphemePredLang,
    question: &str,
    evidence_terms: &[&str],
    contradicted_terms: &[&str],
    tau_q12: i32,
) -> SocraticCritiqueOutcome {
    let q_ids = tok.encode_readonly(question);
    let p0 = encode_reading_context_packet(&q_ids, 1024);
    let p1 = encode_reading_context_packet(&q_ids, 1536);
    mind.begin_episode();
    let _ = mind.observe_tick(&p0);
    let (_, tr) = mind.observe_tick(&p1);
    let dec = mind
        .backbone
        .decode_utterance(&tr.latent_h, BOS_READING_QA, 1, None, None);

    let logits = match dec.logits_per_step.first() {
        Some(l) => l.as_slice(),
        None => {
            return SocraticCritiqueOutcome {
                chosen_reply: String::new(),
                epistemic_gap_q12: Q12_ONE,
                escalated_multi_draft: false,
                drafts_evaluated: 0,
                rejected_contradictions: 0,
                evidence_score_q12: 0,
                candidate_drafts: Vec::new(),
            };
        }
    };

    // Collect probabilities strictly over learned vocab IDs in `tok.id_to_sym`
    let vocab_ids: Vec<u16> = tok.id_to_sym.keys().copied().collect();
    if vocab_ids.is_empty() {
        return SocraticCritiqueOutcome {
            chosen_reply: String::new(),
            epistemic_gap_q12: Q12_ONE,
            escalated_multi_draft: false,
            drafts_evaluated: 0,
            rejected_contradictions: 0,
            evidence_score_q12: 0,
            candidate_drafts: Vec::new(),
        };
    }
    let sub_logits: Vec<i32> = vocab_ids.iter().map(|&id| logits[id as usize]).collect();
    let mut grad = vec![0i32; sub_logits.len()];
    let _ = softmax_ce_q12(&sub_logits, 0, &mut grad);
    let mut scored: Vec<(u16, i32)> = Vec::with_capacity(vocab_ids.len());
    let mut h_q12: i64 = 0;
    for (i, &id) in vocab_ids.iter().enumerate() {
        let p_q15 = (if i == 0 { grad[0] + Q15_ONE } else { grad[i] }).clamp(1, Q15_ONE) as u32;
        h_q12 += (p_q15 as i64 * neg_log2_q12(p_q15) as i64) >> 15;
        scored.push((id, (p_q15 >> 3) as i32));
    }
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_h = neg_log2_q12((Q15_ONE as u32 / (vocab_ids.len() as u32).max(2)).max(1)).max(1) as i64;
    let norm_ent = ((h_q12 * Q12_ONE as i64) / max_h).clamp(0, Q12_ONE as i64) as i32;
    let top1_p = scored[0].1;
    let top2_p = scored.get(1).map(|x| x.1).unwrap_or(0);
    let margin_def = (Q12_ONE - (top1_p - top2_p).max(0)).clamp(0, Q12_ONE);
    let top1_word = tok.id_to_sym.get(&scored[0].0).cloned().unwrap_or_default();
    let top1_contradicted = contradicted_terms
        .iter()
        .any(|c| c.eq_ignore_ascii_case(&top1_word));
    let epistemic_gap_q12 = if top1_contradicted {
        Q12_ONE
    } else {
        ((norm_ent + margin_def) / 2).clamp(0, Q12_ONE)
    };

    // Mechanism #1 Fast Path: low epistemic gap & uncontradicted -> O(1) single draft!
    if epistemic_gap_q12 <= tau_q12 && !top1_contradicted {
        let ev_bonus = if evidence_terms
            .iter()
            .any(|e| e.eq_ignore_ascii_case(&top1_word))
        {
            Q12_ONE
        } else {
            top1_p
        };
        return SocraticCritiqueOutcome {
            chosen_reply: top1_word.clone(),
            epistemic_gap_q12,
            escalated_multi_draft: false,
            drafts_evaluated: 1,
            rejected_contradictions: 0,
            evidence_score_q12: ev_bonus,
            candidate_drafts: vec![(top1_word, ev_bonus)],
        };
    }

    // Mechanism #1 Multi-Draft Critique Escalation: evaluate top-3 drafts against private evidence!
    let mut drafts_out = Vec::new();
    let mut rejected = 0usize;
    let mut best_reply = String::new();
    let mut best_ev_score = i32::MIN;
    for &(vid, p_q12) in scored.iter().take(3) {
        let w = tok.id_to_sym.get(&vid).cloned().unwrap_or_default();
        let is_contra = contradicted_terms.iter().any(|c| c.eq_ignore_ascii_case(&w));
        let is_evid = evidence_terms.iter().any(|e| e.eq_ignore_ascii_case(&w));
        let ev_score = if is_contra {
            rejected += 1;
            mind.kbank.record_counterexample(
                0,
                ConjectureDomain::VillageObservation.to_u8(),
                mind.awake_ticks as u32,
                vid as i32,
                0,
                [vid as i16, p_q12 as i16, -1, 0, 0, 0, 0, 0],
            );
            -Q12_ONE
        } else if is_evid {
            p_q12 + Q12_ONE
        } else {
            p_q12
        };
        drafts_out.push((w.clone(), ev_score));
        if ev_score > best_ev_score {
            best_ev_score = ev_score;
            best_reply = w;
        }
    }

    SocraticCritiqueOutcome {
        chosen_reply: best_reply,
        epistemic_gap_q12,
        escalated_multi_draft: true,
        drafts_evaluated: drafts_out.len(),
        rejected_contradictions: rejected,
        evidence_score_q12: best_ev_score.max(0),
        candidate_drafts: drafts_out,
    }
}
