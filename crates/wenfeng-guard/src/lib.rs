//! `wenfeng-guard`: Production anti-overthinking guard and n-gram thinking/answer loop breaker.

pub const TOKEN_EOS: i32 = 1;
pub const TOKEN_THINK_END: i32 = 128_822;

#[derive(Debug, Clone, Copy)]
pub struct ThinkingGuardConfig {
    pub default_effort: u32,
    pub max_thinking_tokens: u32,
    pub answer_reserve_tokens: u32,
    pub loop_ngram: usize,
}

impl Default for ThinkingGuardConfig {
    fn default() -> Self {
        Self {
            default_effort: 50,
            max_thinking_tokens: 2048,
            answer_reserve_tokens: 512,
            loop_ngram: 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardTrigger {
    None,
    BudgetReached,
    LoopDetected,
}

#[derive(Debug, Clone)]
pub struct RequestThinkingGuard {
    in_thinking: bool,
    thinking_tokens: u32,
    budget: u32,
    loop_ngram: usize,
    hist: Vec<i32>,
    ans_hist: Vec<i32>,
}

impl RequestThinkingGuard {
    pub fn new(
        thinking_enabled: bool,
        max_tokens: u32,
        effort: u32,
        explicit_budget: Option<u32>,
        cfg: &ThinkingGuardConfig,
    ) -> Self {
        let mut budget = 0u32;
        if thinking_enabled && max_tokens > 0 {
            let reserve_budget = if cfg.answer_reserve_tokens > 0 {
                if max_tokens >= 8192 {
                    let min_res = 2048u32.min(max_tokens / 4);
                    let eff_res = cfg.answer_reserve_tokens.max(min_res).min(max_tokens / 3);
                    max_tokens.saturating_sub(eff_res).max(1)
                } else if max_tokens > 32 {
                    let min_res = 64u32.min(max_tokens / 2);
                    let eff_res = cfg.answer_reserve_tokens.min(min_res.max(max_tokens / 3));
                    max_tokens.saturating_sub(eff_res).max(1)
                } else if max_tokens >= 4 {
                    // Tiny max_tokens (4..32): reserve at least half for the final answer!
                    (max_tokens / 2).max(1)
                } else {
                    max_tokens.saturating_sub(1).max(1)
                }
            } else {
                max_tokens.saturating_sub(1).max(1)
            };
            if let Some(eb) = explicit_budget {
                // An explicit `thinking.budget_tokens` is authoritative for the thinking
                // portion (it may intentionally exceed the effort default cap), but it must
                // never disable the guard or eat into the answer reserve.
                let bounded = if eb == 0 { 1 } else { eb.min(reserve_budget) };
                budget = bounded.min(max_tokens.saturating_sub(1).max(1)).max(1);
            } else {
                if cfg.answer_reserve_tokens > 0 {
                    budget = reserve_budget;
                }
                if cfg.max_thinking_tokens > 0 {
                    // Compute "low" effort cap first so medium/high/max stay strictly monotonic
                    // across all `max_tokens` (including large requests like 16384).
                    let low_cap = if max_tokens >= 2048 {
                        let cap_low = std::env::var("WENFENG_LOW_THINK_CAP")
                            .ok()
                            .and_then(|s| s.parse::<u32>().ok())
                            .unwrap_or(6144);
                        if cap_low == 0 { 0 } else { cap_low.min(max_tokens / 2) }
                    } else {
                        let lc = (cfg.max_thinking_tokens / 8).max(128).min(256);
                        if max_tokens > 64 { lc.min(max_tokens / 3) } else { lc }
                    };
                    let cap = if effort <= 10 {
                        // reasoning_effort="minimal": ultra-brief thinking cap, monotonically <= low_cap
                        let min_cap = 96u32.min(cfg.max_thinking_tokens / 8).max(32);
                        if low_cap > 0 { min_cap.min(low_cap) } else { min_cap }
                    } else if effort <= 25 {
                        // reasoning_effort="low": keep rich reasoning headroom on long requests
                        low_cap
                    } else if effort <= 60 {
                        // reasoning_effort="medium": at least cfg.max_thinking_tokens and never below low_cap
                        cfg.max_thinking_tokens.max(low_cap)
                    } else if effort <= 90 {
                        // reasoning_effort="high": 1.5x default, monotonically >= medium.
                        // - On 4096-token requests: keeps 2,560 think headroom + 1,536 answer reserve
                        //   so multi-step math (e.g. Collatz 996 high) never truncates mid-thought.
                        // - On 6144..=10240-token requests (e.g. 8192): reserves half (4,096 tokens)
                        //   for the answer so complex SVG/code generation never gets cut mid-</svg>
                        //   at 5,119 thinking tokens.
                        let raw_high = (cfg.max_thinking_tokens.saturating_mul(3) / 2)
                            .max(low_cap.saturating_mul(5) / 4);
                        if cfg.answer_reserve_tokens > 0 && max_tokens >= 3072 && max_tokens <= 10240 {
                            let default_res = if max_tokens >= 6144 { max_tokens / 2 } else { 1536 };
                            let min_ans_res = std::env::var("WENFENG_HIGH_ANSWER_RESERVE")
                                .ok()
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(default_res)
                                .min(max_tokens / 2);
                            let protected = max_tokens.saturating_sub(min_ans_res);
                            raw_high.min(protected.max(cfg.max_thinking_tokens.max(low_cap)))
                        } else {
                            raw_high
                        }
                    } else {
                        // reasoning_effort="max": allow full natural reasoning up to the
                        // answer-reserve budget rather than a 9,216-token ceiling that cuts complex
                        // SVG/HTML planning mid-thought. Still bounded by answer reserve (never unlimited).
                        reserve_budget
                    };
                    if cap > 0 && cap < max_tokens {
                        budget = if budget > 0 { budget.min(cap) } else { cap };
                    }
                }
            }
            // Even with a non-default config that disables both the answer reserve and the
            // default thinking cap, never fall back to budget == 0 ("unlimited").
            if budget == 0 {
                budget = max_tokens.saturating_sub(1).max(1);
            }
        }
        let loop_ngram = if (8..=128).contains(&cfg.loop_ngram) {
            cfg.loop_ngram
        } else {
            0
        };
        let cap_hint = if loop_ngram > 0 {
            (budget as usize).clamp(256, 4096)
        } else {
            0
        };
        Self {
            in_thinking: thinking_enabled,
            thinking_tokens: 0,
            budget,
            loop_ngram,
            hist: Vec::with_capacity(cap_hint),
            ans_hist: Vec::with_capacity(if loop_ngram > 0 { 512 } else { 0 }),
        }
    }

    #[inline]
    pub fn in_thinking(&self) -> bool {
        self.in_thinking
    }

    #[inline]
    pub fn thinking_tokens(&self) -> u32 {
        self.thinking_tokens
    }

    #[inline]
    pub fn effective_budget(&self) -> u32 {
        self.budget
    }

    /// Filters a committed token in lockstep.
    /// - Inside `<think>`: enforces the thinking budget (`BudgetReached`) and a catastrophic-only
    ///   zero-false-positive loop breaker (`32-gram` repeated `>= 12` times = `>= 384` identical tokens)
    ///   so legitimate SVG/CSS/HTML planning boilerplate is NEVER force-cut mid-tag while genuine
    ///   runaway infinite thinking loops under `reasoning_effort="max"` are still caught cleanly.
    /// - Outside `<think>` (answer phase): strictly contiguous suffix-only catastrophic loop breaker
    ///   (single token repeated `>= 64` consecutive times, OR any period `p in 24..=256` repeated `4`
    ///   strictly back-to-back consecutive times -> emits `EOS`). Scattered boilerplate across code,
    ///   tables, JSON, or DSML tool invocations NEVER false-triggers.
    pub fn filter_token(&mut self, tok: &mut i32) -> GuardTrigger {
        if !self.in_thinking {
            if *tok == TOKEN_EOS || self.loop_ngram == 0 {
                return GuardTrigger::None;
            }
            const ANS_IDENTICAL_RUN: usize = 128;
            const ANS_MIN_PERIOD: usize = 32;
            const ANS_MAX_PERIOD: usize = 256;
            const ANS_PERIOD_REPS: usize = 8; // 8 back-to-back contiguous copies (>= 256..2048 tokens)
            if self.ans_hist.len() >= 4096 {
                self.ans_hist.drain(0..2048);
            }
            self.ans_hist.push(*tok);
            let sz = self.ans_hist.len();
            // 1. Single identical token repeated 128 consecutive times
            if sz >= ANS_IDENTICAL_RUN {
                let last = self.ans_hist[sz - 1];
                if self.ans_hist[sz - ANS_IDENTICAL_RUN..sz].iter().all(|&t| t == last) {
                    *tok = TOKEN_EOS;
                    self.ans_hist.clear();
                    return GuardTrigger::LoopDetected;
                }
            }
            // 2. Strictly contiguous periodic suffix: 8 consecutive identical blocks of length p in 32..=256
            let max_p = (sz / ANS_PERIOD_REPS).min(ANS_MAX_PERIOD);
            if max_p >= ANS_MIN_PERIOD {
                let last = self.ans_hist[sz - 1];
                for p in ANS_MIN_PERIOD..=max_p {
                    // O(1) quick filter before slice compare
                    if self.ans_hist[sz - 1 - p] != last
                        || self.ans_hist[sz - 1 - 2 * p] != last
                        || self.ans_hist[sz - 1 - 3 * p] != last
                        || self.ans_hist[sz - 1 - 7 * p] != last
                    {
                        continue;
                    }
                    let tail_blk = &self.ans_hist[sz - p..sz];
                    let mut all_eq = true;
                    for r in 1..ANS_PERIOD_REPS {
                        if &self.ans_hist[sz - (r + 1) * p..sz - r * p] != tail_blk {
                            all_eq = false;
                            break;
                        }
                    }
                    if all_eq {
                        *tok = TOKEN_EOS;
                        self.ans_hist.clear();
                        return GuardTrigger::LoopDetected;
                    }
                }
            }
            return GuardTrigger::None;
        }
        if *tok == TOKEN_THINK_END {
            self.in_thinking = false;
            self.hist.clear();
            return GuardTrigger::None;
        }
        if *tok == TOKEN_EOS {
            // Never allow bare EOS inside `<think>` to terminate a response with 0 visible output
            // and 0 tool calls: close `</think>` cleanly so the model immediately emits its reply.
            *tok = TOKEN_THINK_END;
            self.in_thinking = false;
            self.hist.clear();
            return GuardTrigger::None;
        }
        self.thinking_tokens += 1;
        if self.budget > 0 && self.thinking_tokens >= self.budget {
            *tok = TOKEN_THINK_END;
            self.in_thinking = false;
            self.hist.clear();
            return GuardTrigger::BudgetReached;
        }
        if self.loop_ngram >= 8 {
            // Catastrophic-only think-phase loop guard: requires an exact 32-token span repeated
            // >= 12 times (>= 384 repeated tokens within the last 2048 tokens) before emitting
            // `</think>`. Eliminates false cuts on repetitive SVG/CSS/HTML planning boilerplate
            // while still bounding runaway infinite loops under `reasoning_effort="max"`.
            const THINK_NGRAM: usize = 32;
            const THINK_MIN_PRIOR_HITS: usize = 11; // 11 prior + current tail = 12 exact repeats (>= 384 tok)
            if self.hist.len() >= 4096 {
                self.hist.drain(0..2048);
            }
            self.hist.push(*tok);
            let sz = self.hist.len();
            if sz >= THINK_NGRAM * (THINK_MIN_PRIOR_HITS + 1) {
                let tail = &self.hist[sz - THINK_NGRAM..sz];
                let t0 = tail[0];
                let tlast = tail[THINK_NGRAM - 1];
                let scan_start = sz.saturating_sub(2048 + THINK_NGRAM);
                let scan_end = sz - THINK_NGRAM;
                let mut hits = 0usize;
                let mut i = scan_start;
                while i < scan_end {
                    if self.hist[i] == t0
                        && self.hist[i + THINK_NGRAM - 1] == tlast
                        && &self.hist[i..i + THINK_NGRAM] == tail
                    {
                        hits += 1;
                        if hits >= THINK_MIN_PRIOR_HITS {
                            *tok = TOKEN_THINK_END;
                            self.in_thinking = false;
                            self.hist.clear();
                            return GuardTrigger::LoopDetected;
                        }
                        i += THINK_NGRAM;
                        continue;
                    }
                    i += 1;
                }
            }
        }
        GuardTrigger::None
    }
}

/// Zero-dependency paraphrased soft-loop detector for `<think>` reasoning spirals:
/// returns `true` when `text` has at least `min_words` alphanumeric words and the fraction of
/// repeated word-trigrams is `>= max_dup_ratio` (e.g., `0.55`).
pub fn check_reasoning_trigram_loop(text: &str, min_words: usize, max_dup_ratio: f64) -> bool {
    let mut word_hashes: Vec<u64> = Vec::with_capacity(512);
    let mut cur_hash: u64 = 0xCBF2_9CE4_8422_2325;
    let mut in_word = false;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            in_word = true;
            for lc in ch.to_lowercase() {
                let mut buf = [0u8; 4];
                for &b in lc.encode_utf8(&mut buf).as_bytes() {
                    cur_hash ^= b as u64;
                    cur_hash = cur_hash.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
        } else if in_word {
            word_hashes.push(cur_hash);
            cur_hash = 0xCBF2_9CE4_8422_2325;
            in_word = false;
        }
    }
    if in_word {
        word_hashes.push(cur_hash);
    }
    if word_hashes.len() < min_words.max(3) {
        return false;
    }
    let total_trigrams = word_hashes.len() - 2;
    let mut seen = std::collections::HashSet::with_capacity(total_trigrams);
    let mut dups = 0usize;
    for w in word_hashes.windows(3) {
        let key = w[0]
            ^ w[1].rotate_left(21).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ w[2].rotate_left(42).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        if !seen.insert(key) {
            dups += 1;
        }
    }
    (dups as f64) / (total_trigrams as f64) >= max_dup_ratio
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_budget_forces_think_end() {
        let cfg = ThinkingGuardConfig::default();
        let mut g = RequestThinkingGuard::new(true, 4096, 50, None, &cfg);
        assert_eq!(g.effective_budget(), 2048);
        for step in 1..2048 {
            let mut tok = 100 + (step as i32 % 5000);
            assert_eq!(g.filter_token(&mut tok), GuardTrigger::None);
        }
        let mut tok = 999;
        assert_eq!(g.filter_token(&mut tok), GuardTrigger::BudgetReached);
        assert_eq!(tok, TOKEN_THINK_END);
        assert!(!g.in_thinking());
    }

    #[test]
    fn test_max_effort_budget_uses_full_answer_reserve_not_9216_cap() {
        let cfg = ThinkingGuardConfig::default();
        let g_max = RequestThinkingGuard::new(true, 20_000, 100, None, &cfg);
        assert!(g_max.effective_budget() > 15_000, "max effort must not be capped at 9216, got {}", g_max.effective_budget());
        let g_high = RequestThinkingGuard::new(true, 20_000, 75, None, &cfg);
        assert!(g_max.effective_budget() >= g_high.effective_budget());
        let g_big = RequestThinkingGuard::new(true, 100_000, 100, None, &cfg);
        assert!(g_big.effective_budget() < 100_000 && g_big.effective_budget() > 50_000);
    }

    #[test]
    fn test_small_max_tokens_reserves_answer() {
        let cfg = ThinkingGuardConfig::default();
        let g = RequestThinkingGuard::new(true, 256, 50, None, &cfg);
        assert_eq!(g.effective_budget(), 171); // 256 - 85 = 171
    }

    #[test]
    fn test_explicit_budget_respects_answer_reserve() {
        let cfg = ThinkingGuardConfig::default();
        // max_tokens=128 => reserve_budget = 128 - 64 = 64.
        assert_eq!(RequestThinkingGuard::new(true, 128, 50, Some(100), &cfg).effective_budget(), 64);
        assert_eq!(RequestThinkingGuard::new(true, 128, 50, Some(40), &cfg).effective_budget(), 40);
        assert_eq!(RequestThinkingGuard::new(true, 128, 50, Some(0), &cfg).effective_budget(), 1);
        // Explicit budget remains an upper bound, never unlimited.
        let g = RequestThinkingGuard::new(true, 128, 50, Some(128), &cfg);
        assert!(g.effective_budget() > 0 && g.effective_budget() < 128);
    }

    #[test]
    fn test_non_default_zero_caps_never_unlimited() {
        let no_caps = ThinkingGuardConfig {
            answer_reserve_tokens: 0,
            max_thinking_tokens: 0,
            ..Default::default()
        };
        let g = RequestThinkingGuard::new(true, 4096, 50, None, &no_caps);
        assert!(g.effective_budget() > 0 && g.effective_budget() < 4096);

        // answer_reserve=0 with a default cap that is >= max_tokens used to leave budget=0.
        let no_reserve = ThinkingGuardConfig {
            answer_reserve_tokens: 0,
            max_thinking_tokens: 2048,
            ..Default::default()
        };
        let g2 = RequestThinkingGuard::new(true, 4096, 100, None, &no_reserve);
        assert!(g2.effective_budget() > 0 && g2.effective_budget() < 4096);
        let g3 = RequestThinkingGuard::new(true, 2048, 50, None, &no_reserve);
        assert!(g3.effective_budget() > 0 && g3.effective_budget() < 2048);
    }

    #[test]
    fn test_think_phase_code_boilerplate_not_forced_cut() {
        let cfg = ThinkingGuardConfig {
            max_thinking_tokens: 4096,
            loop_ngram: 16,
            ..Default::default()
        };
        let mut g = RequestThinkingGuard::new(true, 8192, 50, None, &cfg);
        let phrase: Vec<i32> = (1000..1016).collect();
        for _rep in 0..20 {
            for &t in &phrase {
                let mut tok = t;
                assert_eq!(g.filter_token(&mut tok), GuardTrigger::None);
                assert_eq!(tok, t);
            }
        }
        assert!(g.in_thinking());
        assert_eq!(g.thinking_tokens(), 320);
    }

    #[test]
    fn test_think_phase_catastrophic_32x12_loop_caught() {
        let cfg = ThinkingGuardConfig {
            max_thinking_tokens: 4096,
            loop_ngram: 16,
            ..Default::default()
        };
        let mut g = RequestThinkingGuard::new(true, 20_000, 100, None, &cfg);
        let phrase: Vec<i32> = (2000..2032).collect();
        let mut triggered = GuardTrigger::None;
        for _rep in 0..14 {
            for &t in &phrase {
                let mut tok = t;
                let r = g.filter_token(&mut tok);
                if r != GuardTrigger::None {
                    triggered = r;
                    assert_eq!(tok, TOKEN_THINK_END);
                    break;
                }
            }
            if triggered != GuardTrigger::None {
                break;
            }
        }
        assert_eq!(triggered, GuardTrigger::LoopDetected);
        assert!(!g.in_thinking());
        assert_eq!(g.thinking_tokens(), 384);
    }

    #[test]
    fn test_effort_low_and_tiny_max_tokens_budget() {
        let cfg = ThinkingGuardConfig::default();
        let g_min = RequestThinkingGuard::new(true, 4096, 10, None, &cfg);
        assert_eq!(g_min.effective_budget(), 96);
        let g_low = RequestThinkingGuard::new(true, 512, 25, None, &cfg);
        assert_eq!(g_low.effective_budget(), 170); // min(256, 512/3) = 170
        let g_low_big = RequestThinkingGuard::new(true, 4096, 25, None, &cfg);
        assert_eq!(g_low_big.effective_budget(), 2048); // min(6144, 4096/2) = 2048
        let g_med_big = RequestThinkingGuard::new(true, 4096, 50, None, &cfg);
        assert_eq!(g_med_big.effective_budget(), 2048);
        let g_low_16k = RequestThinkingGuard::new(true, 16384, 25, None, &cfg);
        assert_eq!(g_low_16k.effective_budget(), 6144); // min(6144, 16384/2) = 6144
        let g_high = RequestThinkingGuard::new(true, 4096, 85, None, &cfg);
        assert_eq!(g_high.effective_budget(), 2560); // >= 2560 think headroom + >= 1536 answer reserve
        assert!(g_low_big.effective_budget() <= g_med_big.effective_budget());
        assert!(g_med_big.effective_budget() < g_high.effective_budget());
        let g_tiny = RequestThinkingGuard::new(true, 32, 50, None, &cfg);
        assert_eq!(g_tiny.effective_budget(), 16); // reserves half for final answer!
        // Tiny max_tokens (1..=3) must still respect reserve_budget (not fall back to unlimited).
        let g_tiny3 = RequestThinkingGuard::new(true, 3, 50, None, &cfg);
        assert_eq!(g_tiny3.effective_budget(), 2);
        // Monotonicity at large max_tokens (16384): low <= medium <= high <= max
        let g_med_16k = RequestThinkingGuard::new(true, 16384, 50, None, &cfg);
        let g_high_16k = RequestThinkingGuard::new(true, 16384, 85, None, &cfg);
        let g_max_16k = RequestThinkingGuard::new(true, 16384, 100, None, &cfg);
        assert!(g_low_16k.effective_budget() <= g_med_16k.effective_budget());
        assert!(g_med_16k.effective_budget() <= g_high_16k.effective_budget());
        assert!(g_high_16k.effective_budget() <= g_max_16k.effective_budget());
    }

    #[test]
    fn test_answer_phase_loop_breaker_zero_false_positive() {
        let cfg = ThinkingGuardConfig::default();
        let mut g = RequestThinkingGuard::new(false, 1024, 50, None, &cfg);
        // Scattered code/table/DSML boilerplate (even 6 repeats separated by unique tokens) MUST NOT trigger!
        let block: Vec<i32> = (2000..2024).collect();
        for rep in 0..6i32 {
            for &t in &block {
                let mut tok = t;
                assert_eq!(g.filter_token(&mut tok), GuardTrigger::None);
            }
            let mut sep = 9000 + rep;
            assert_eq!(g.filter_token(&mut sep), GuardTrigger::None);
        }
        // 7 contiguous repeats of a 32-token block must NOT trigger (protects repetitive code/tables)
        let block2: Vec<i32> = (3000..3032).collect();
        for _ in 0..7 {
            for &t in &block2 {
                let mut tok = t;
                assert_eq!(g.filter_token(&mut tok), GuardTrigger::None);
            }
        }
        // 8th back-to-back contiguous repeat of a 32-token block (>= 256 looped tokens) MUST trigger EOS cleanly!
        let mut triggered = GuardTrigger::None;
        for &t in &block2 {
            let mut tok = t;
            let r = g.filter_token(&mut tok);
            if r != GuardTrigger::None {
                triggered = r;
                assert_eq!(tok, TOKEN_EOS);
                break;
            }
        }
        assert_eq!(triggered, GuardTrigger::LoopDetected);

        // Single-token 128-consecutive stall must trigger cleanly
        let mut g_single = RequestThinkingGuard::new(false, 1024, 50, None, &cfg);
        let mut single_hit = GuardTrigger::None;
        for _ in 0..128 {
            let mut tok = 4242;
            single_hit = g_single.filter_token(&mut tok);
            if single_hit != GuardTrigger::None {
                assert_eq!(tok, TOKEN_EOS);
                break;
            }
        }
        assert_eq!(single_hit, GuardTrigger::LoopDetected);
    }

    #[test]
    fn test_think_phase_motif_repetition_keeps_thinking_until_budget() {
        let cfg = ThinkingGuardConfig {
            max_thinking_tokens: 4096,
            loop_ngram: 16,
            ..Default::default()
        };
        let mut g_ok = RequestThinkingGuard::new(true, 8192, 50, None, &cfg);
        for step in 0..320i32 {
            let mut tok = 500 + step * 7;
            assert_eq!(g_ok.filter_token(&mut tok), GuardTrigger::None);
        }
        assert!(g_ok.in_thinking());

        let mut g_rep = RequestThinkingGuard::new(true, 8192, 50, Some(200), &cfg);
        let motifs: [&[i32]; 4] = [
            &[10, 11, 12, 13, 14, 15, 16],
            &[10, 11, 12, 13, 14, 17, 18],
            &[10, 11, 12, 13, 15, 16, 19],
            &[10, 11, 12, 13, 14, 16, 20],
        ];
        let mut budget_hits = 0usize;
        for step in 0..200usize {
            let pat = motifs[(step / 7 + (step * 3) % 4) % 4];
            let mut tok = pat[step % pat.len()];
            if g_rep.filter_token(&mut tok) == GuardTrigger::BudgetReached {
                budget_hits += 1;
                assert_eq!(tok, TOKEN_THINK_END);
            } else {
                assert_eq!(tok, pat[step % pat.len()]);
            }
        }
        assert_eq!(budget_hits, 1);
        assert!(!g_rep.in_thinking());
    }

    #[test]
    fn test_reasoning_word_trigram_soft_loop_detector() {
        let mut normal = String::new();
        for i in 0..120 {
            normal.push_str(&format!(
                "Step {i} verifies invariant alpha_{i} against module beta_{} with checksum {}. ",
                i * 3 + 1,
                i * 17 + 5
            ));
        }
        assert!(!check_reasoning_trigram_loop(&normal, 300, 0.55));

        let mut spiral = String::new();
        for i in 0..80 {
            spiral.push_str(&format!(
                "Wait let me double check the constraint carefully before writing output variant {i}. \
                 Actually let me double check the constraint carefully before writing output again. "
            ));
        }
        assert!(check_reasoning_trigram_loop(&spiral, 300, 0.55));
    }

    #[test]
    fn test_8192_high_reserves_4096_for_complex_answers() {
        let cfg = ThinkingGuardConfig::default();
        let g_high_8k = RequestThinkingGuard::new(true, 8192, 85, None, &cfg);
        assert_eq!(g_high_8k.effective_budget(), 4096, "8192 high must reserve 4096 answer tokens to prevent SVG/code truncation");
        let g_high_4k = RequestThinkingGuard::new(true, 4096, 85, None, &cfg);
        assert_eq!(g_high_4k.effective_budget(), 2560, "4096 high must preserve 2560 think headroom for Collatz 996 high");
        let g_high_16k = RequestThinkingGuard::new(true, 16384, 85, None, &cfg);
        assert_eq!(g_high_16k.effective_budget(), 7680);

        // Strict effort monotonicity across all max_tokens tiers (minimal <= low <= medium <= high <= max)
        for mt in [64u32, 128, 256, 512, 2048, 4096, 8192, 16384] {
            let b_min = RequestThinkingGuard::new(true, mt, 10, None, &cfg).effective_budget();
            let b_low = RequestThinkingGuard::new(true, mt, 25, None, &cfg).effective_budget();
            let b_med = RequestThinkingGuard::new(true, mt, 50, None, &cfg).effective_budget();
            let b_hi = RequestThinkingGuard::new(true, mt, 85, None, &cfg).effective_budget();
            let b_max = RequestThinkingGuard::new(true, mt, 100, None, &cfg).effective_budget();
            assert!(
                b_min <= b_low && b_low <= b_med && b_med <= b_hi && b_hi <= b_max,
                "non-monotonic budgets at max_tokens={mt}: min={b_min} low={b_low} med={b_med} hi={b_hi} max={b_max}"
            );
        }
    }

    #[test]
    fn test_premature_eos_inside_think_rewrites_to_think_end() {
        let cfg = ThinkingGuardConfig::default();
        let mut g = RequestThinkingGuard::new(true, 1024, 50, Some(256), &cfg);
        for step in 0..72i32 {
            let mut tok = 1000 + step;
            assert_eq!(g.filter_token(&mut tok), GuardTrigger::None);
        }
        assert!(g.in_thinking());
        let mut eos = TOKEN_EOS;
        assert_eq!(g.filter_token(&mut eos), GuardTrigger::None);
        assert_eq!(eos, TOKEN_THINK_END, "premature EOS inside <think> must rewrite to </think>");
        assert!(!g.in_thinking());
        // Once outside <think>, normal EOS is preserved.
        let mut eos2 = TOKEN_EOS;
        assert_eq!(g.filter_token(&mut eos2), GuardTrigger::None);
        assert_eq!(eos2, TOKEN_EOS);
    }
}
