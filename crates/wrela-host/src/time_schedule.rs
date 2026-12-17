//! Phase 40 §3.2 / S2 Host Scheduling Extensions built on the pinned
//! `crate::time_bridge` rational arithmetic (`Credit`, `Timebase`, `Pacer`):
//! - `Tick64 { hi: u32, lo: u32 }` split-word rollover (`2^32 - 1 -> 2^32`,
//!   century witness `(14, 2_942_457_856)`), periodic clock invariance, and
//!   full-word overflow rejection.
//! - `RolloverQueue<T>` deterministic delayed-work queue across 32-bit rollover,
//!   pause, resume, and rate changes.
//! - `BurstBatcher` & `BatchPacer` for constant-rate headless burst submissions
//!   (`64..=1024` ticks per batch) using single widened `Credit::advance` while
//!   clamping strictly at the earliest queued event or mandatory stop tick.
//! - `DisplayInterp` exact integer Q16 interpolation (`60 / 120 / 240 Hz` over
//!   fixed `20 Hz` proper ticks) with zero floating-point arithmetic.

use crate::time_bridge::{Credit, Error, Timebase, ONE};

/// Minimum recommended headless burst submission size (§3.2.3).
pub const BURST_BATCH_MIN: u64 = 64;
/// Maximum headless burst submission size (§3.2.3).
pub const BURST_BATCH_MAX: u64 = 1024;
/// One 365-day year at 20 Hz (`630,720,000` ticks).
pub const YEAR_TICKS: u64 = 630_720_000;
/// One 100-year century at 20 Hz (`63,072,000,000` ticks == `(hi: 14, lo: 2,942,457,856)`).
pub const CENTURY_TICKS: Tick64 = Tick64 {
    hi: 14,
    lo: 2_942_457_856,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    Bridge(Error),
    TickOverflow,
    SequenceOverflow,
    InvalidBatchSize,
}

impl From<Error> for ScheduleError {
    fn from(e: Error) -> Self {
        Self::Bridge(e)
    }
}

/// S2 split-word 64-bit world tick (`t = hi * 2^32 + lo`).
/// Low word suffices for `@1x/@4x/@16x/@64x` clocks; delays & queues compare both words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tick64 {
    pub hi: u32,
    pub lo: u32,
}

impl Tick64 {
    pub const ZERO: Self = Self { hi: 0, lo: 0 };

    pub const fn new(hi: u32, lo: u32) -> Self {
        Self { hi, lo }
    }

    pub const fn from_u64(t: u64) -> Self {
        Self {
            hi: (t >> 32) as u32,
            lo: t as u32,
        }
    }

    pub const fn to_u64(self) -> u64 {
        ((self.hi as u64) << 32) | (self.lo as u64)
    }

    /// Increment by `delta` ticks with explicit carry and overflow rejection.
    pub fn checked_add(self, delta: u64) -> Result<Self, ScheduleError> {
        let sum = self
            .to_u64()
            .checked_add(delta)
            .ok_or(ScheduleError::TickOverflow)?;
        Ok(Self::from_u64(sum))
    }

    /// Single-tick increment carrying `u32::MAX -> (hi + 1, 0)`.
    pub fn next(self) -> Result<Self, ScheduleError> {
        if self.lo == u32::MAX {
            let hi = self
                .hi
                .checked_add(1)
                .ok_or(ScheduleError::TickOverflow)?;
            Ok(Self { hi, lo: 0 })
        } else {
            Ok(Self {
                hi: self.hi,
                lo: self.lo + 1,
            })
        }
    }

    /// Periodic clock firing check for power-of-two periods dividing 2^32 (`1, 4, 16, 64`).
    /// Invariant across 32-bit rollover because `period | 2^32`.
    pub fn periodic_active(self, period_pow2: u32) -> bool {
        debug_assert!(period_pow2.is_power_of_two());
        (self.lo & (period_pow2 - 1)) == 0
    }
}

/// Queued work item scheduled for an exact 64-bit world tick (survives `u32::MAX -> 2^32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueuedWork<T> {
    pub due: Tick64,
    pub seq: u64,
    pub payload: T,
}

/// Deterministic queue of delayed work indexed by full 64-bit `Tick64` so delays
/// crossing `2^32 - 1 -> 2^32` never wrap or fire early, and survive pause/resume.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RolloverQueue<T> {
    items: Vec<QueuedWork<T>>,
    next_seq: u64,
}

impl<T> RolloverQueue<T> {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            next_seq: 1,
        }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Enqueue work at `now + delay_ticks`, rejecting 64-bit tick overflow.
    pub fn schedule_after(
        &mut self,
        now: Tick64,
        delay_ticks: u64,
        payload: T,
    ) -> Result<Tick64, ScheduleError> {
        let due = now.checked_add(delay_ticks)?;
        let seq = self.next_seq;
        self.next_seq = seq.checked_add(1).ok_or(ScheduleError::SequenceOverflow)?;
        self.items.push(QueuedWork { due, seq, payload });
        self.items.sort_by_key(|item| (item.due, item.seq));
        Ok(due)
    }

    /// Canonical ordered contents and the next sequence, including when
    /// empty. Reusing a sequence after restore would alias a prior receipt.
    pub fn checkpoint_parts(&self) -> (u64, &[QueuedWork<T>]) {
        (self.next_seq, &self.items)
    }

    /// Earliest scheduled 64-bit tick in the queue, if any.
    pub fn next_due(&self) -> Option<Tick64> {
        self.items.first().map(|item| item.due)
    }

    /// Drain all items with `due <= now` in canonical `(due, seq)` order.
    pub fn drain_due(&mut self, now: Tick64) -> Vec<QueuedWork<T>> {
        let split = self.items.partition_point(|item| item.due <= now);
        self.items.drain(..split).collect()
    }
}

/// Result of one constant-rate headless burst submission (§3.2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BurstBatchReport {
    pub ticks: u64,
    pub scheduled_dt_us: u64,
    pub deadline_us: u64,
    pub credit: Credit,
    pub rate_q16: u32,
    pub slipped: bool,
}

/// Headless burst planner (§3.2.3) that selects batches in `1..=preferred_batch`
/// (preferred `64..=1024`) while clamping strictly at the earliest queued event,
/// stop tick, or horizon so no stop or queued event is ever skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BurstBatcher {
    pub preferred_batch: u64,
}

impl BurstBatcher {
    pub fn new(preferred_batch: u64) -> Result<Self, ScheduleError> {
        if !(BURST_BATCH_MIN..=BURST_BATCH_MAX).contains(&preferred_batch) {
            return Err(ScheduleError::InvalidBatchSize);
        }
        Ok(Self { preferred_batch })
    }

    pub fn next_batch_len(
        self,
        now: Tick64,
        horizon: Tick64,
        next_event: Option<Tick64>,
        stop_tick: Option<Tick64>,
    ) -> u64 {
        let now_u = now.to_u64();
        let mut limit = horizon.to_u64();
        if let Some(ev) = next_event {
            limit = limit.min(ev.to_u64());
        }
        if let Some(stop) = stop_tick {
            limit = limit.min(stop.to_u64());
        }
        if limit <= now_u {
            return 0;
        }
        (limit - now_u).min(self.preferred_batch)
    }
}

/// Compare exact fractions without product overflow (Euclidean reciprocal step).
fn compare_ratio(mut a: u128, mut b: u128, mut c: u128, mut d: u128) -> std::cmp::Ordering {
    let mut reverse = false;
    loop {
        let order = (a / b).cmp(&(c / d));
        let (x, y) = (a % b, c % d);
        if !order.is_eq() || x == 0 || y == 0 {
            let result = order.then_with(|| x.cmp(&y));
            return if reverse { result.reverse() } else { result };
        }
        (a, b, c, d) = (b, x, d, y);
        reverse = !reverse;
    }
}

/// Constant-rate headless burst pacer using `Credit::advance(rate, batch_ticks)`
/// directly (exact single widened `divmod`, never multiplying a rounded single-tick
/// interval by `n`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchPacer {
    timebase: Timebase,
    origin: u64,
    last: u64,
    deadline_us: u64,
    credit: Credit,
    rate: u32,
    jitter_us: u64,
}

impl BatchPacer {
    pub fn new(
        timebase: Timebase,
        origin: u64,
        rate: u32,
        jitter_us: u64,
    ) -> Result<Self, ScheduleError> {
        if rate == 0 {
            return Err(Error::ZeroRate.into());
        }
        Ok(Self {
            timebase,
            origin,
            last: origin,
            deadline_us: 0,
            credit: Credit::default(),
            rate,
            jitter_us,
        })
    }

    pub fn deadline(&self) -> (u64, Credit) {
        (self.deadline_us, self.credit)
    }

    pub fn advance_batch(
        &mut self,
        now: u64,
        batch_ticks: u64,
    ) -> Result<BurstBatchReport, ScheduleError> {
        if now < self.last {
            return Err(Error::Regression.into());
        }
        if batch_ticks == 0 || batch_ticks > BURST_BATCH_MAX {
            return Err(ScheduleError::InvalidBatchSize);
        }
        let (dt, next_credit) = self.credit.advance(self.rate, batch_ticks)?;
        let next_deadline = self
            .deadline_us
            .checked_add(dt)
            .ok_or(Error::PrecisionLimit)?;
        let elapsed = now.checked_sub(self.origin).ok_or(Error::Regression)?;
        let (whole, rem) = self.timebase.split(elapsed);
        let (hz_num, _) = self.timebase.frequency();
        let planned = u128::from(next_deadline);
        let delta = planned.abs_diff(whole);
        let (p, q) = next_credit.fraction();
        let slipped = match delta.cmp(&u128::from(self.jitter_us)) {
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Equal if self.jitter_us == 0 => {
                !compare_ratio(u128::from(rem), u128::from(hz_num), p, q).is_eq()
            }
            std::cmp::Ordering::Equal if whole > planned => {
                compare_ratio(u128::from(rem), u128::from(hz_num), p, q).is_gt()
            }
            std::cmp::Ordering::Equal => {
                compare_ratio(u128::from(rem), u128::from(hz_num), p, q).is_lt()
            }
        };
        self.last = now;
        self.deadline_us = next_deadline;
        self.credit = next_credit;
        Ok(BurstBatchReport {
            ticks: batch_ticks,
            scheduled_dt_us: dt,
            deadline_us: next_deadline,
            credit: next_credit,
            rate_q16: self.rate,
            slipped,
        })
    }
}

/// Exact integer Q16 display-refresh interpolation helper (§3.2.3).
/// Keeps `ProperTick` fixed at 20 Hz (`50,000 µs`) while producing an exact
/// `alpha_q16 ∈ 0..=65536` for arbitrary refresh rates (`60 / 120 / 240 Hz`)
/// with zero floating-point arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayInterp;

impl DisplayInterp {
    pub fn alpha_q16(
        prev_tick_us: u64,
        next_tick_us: u64,
        display_us: u64,
    ) -> Result<u32, ScheduleError> {
        if next_tick_us <= prev_tick_us {
            return Err(Error::Timebase.into());
        }
        if display_us < prev_tick_us {
            return Err(Error::Regression.into());
        }
        let span = u128::from(next_tick_us - prev_tick_us);
        let offset = u128::from(display_us - prev_tick_us).min(span);
        Ok(((offset * u128::from(ONE)) / span) as u32)
    }

    pub fn refresh_alpha_q16(refresh_hz: u32, subframe_idx: u64) -> Result<u32, ScheduleError> {
        if refresh_hz == 0 {
            return Err(Error::Timebase.into());
        }
        let num = (u128::from(subframe_idx) * 20) % u128::from(refresh_hz);
        Ok(((num * u128::from(ONE)) / u128::from(refresh_hz)) as u32)
    }

    pub fn lerp_q16(prev: i32, next: i32, alpha_q16: u32) -> i32 {
        let a = i64::from(alpha_q16.min(ONE));
        let delta = i64::from(next) - i64::from(prev);
        (i64::from(prev) + ((delta * a) >> 16)) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time_bridge::Pacer;

    #[test]
    fn high_word_rollover_preserves_queued_work_pause_and_periodic_clocks() {
        assert_eq!(Tick64::from_u64(100 * YEAR_TICKS), CENTURY_TICKS);
        assert_eq!(CENTURY_TICKS.to_u64(), 63_072_000_000);
        assert_eq!(
            Tick64::new(u32::MAX, u32::MAX).next(),
            Err(ScheduleError::TickOverflow)
        );

        let mut tick = Tick64::new(0, u32::MAX - 3);
        let mut queue = RolloverQueue::new();
        let due_before = queue.schedule_after(tick, 2, "pre_rollover").unwrap();
        let due_across = queue.schedule_after(tick, 6, "post_rollover").unwrap();
        assert_eq!(due_before, Tick64::new(0, u32::MAX - 1));
        assert_eq!(due_across, Tick64::new(1, 2));
        assert!(due_across > due_before);
        assert!(due_across.lo < due_before.lo);

        let mut pacer =
            Pacer::from_clock(Timebase::new(24_000_000, 1).unwrap(), 100, 3 * ONE, 0).unwrap();
        let mut fired = Vec::new();
        let mut now = 100u64;
        for step in 0..8 {
            if step == 4 {
                let saved_deadline = pacer.deadline();
                pacer.pause(now).unwrap();
                now += 41;
                assert!(pacer.poll(now).unwrap().is_none());
                pacer.resume(now).unwrap();
                assert_eq!(pacer.deadline(), saved_deadline);
            }
            now += 1_200_000;
            assert!(pacer.poll(now).unwrap().is_some());
            tick = tick.next().unwrap();
            for period in [1u32, 4, 16, 64] {
                assert_eq!(
                    tick.periodic_active(period),
                    tick.to_u64() % u64::from(period) == 0
                );
            }
            for item in queue.drain_due(tick) {
                fired.push((tick, item.payload));
            }
        }
        assert_eq!(
            fired,
            vec![
                (Tick64::new(0, u32::MAX - 1), "pre_rollover"),
                (Tick64::new(1, 2), "post_rollover"),
            ]
        );
        assert!(queue.is_empty());
    }

    #[test]
    fn burst_batcher_matches_single_step_and_stops_at_queued_events() {
        assert_eq!(BurstBatcher::new(32), Err(ScheduleError::InvalidBatchSize));
        assert_eq!(
            BurstBatcher::new(2048),
            Err(ScheduleError::InvalidBatchSize)
        );
        let batcher = BurstBatcher::new(256).unwrap();

        let start = Tick64::new(0, u32::MAX - 100);
        let horizon = start.checked_add(600).unwrap();
        let event_tick = start.checked_add(150).unwrap();
        let stop_tick = start.checked_add(400).unwrap();

        let b1 = batcher.next_batch_len(start, horizon, Some(event_tick), Some(stop_tick));
        assert_eq!(b1, 150);
        let b2 = batcher.next_batch_len(event_tick, horizon, None, Some(stop_tick));
        assert_eq!(b2, 250);
        assert_eq!(
            batcher.next_batch_len(stop_tick, horizon, None, Some(stop_tick)),
            0
        );

        let mut batched = BatchPacer::new(Timebase::MICROSECONDS, 0, 3 * ONE, 0).unwrap();
        let mut single = Pacer::new(0, 3 * ONE, 0).unwrap();
        let r1 = batched.advance_batch(2_500_000, 150).unwrap();
        assert_eq!(r1.ticks, 150);
        assert!(!r1.slipped);
        let r2 = batched.advance_batch(6_666_667, 250).unwrap();
        assert_eq!(r2.ticks, 250);
        assert!(r2.slipped); // exact deadline is 6,666,666 + 2/3 us -> 6,666,667 is 1/3 us late!
        for _ in 0..400 {
            let _ = single.poll(10_000_000).unwrap().unwrap();
        }
        assert_eq!(batched.deadline(), single.deadline());
        assert_eq!(
            batched.advance_batch(10_000_000, 0),
            Err(ScheduleError::InvalidBatchSize)
        );
        assert_eq!(
            batched.advance_batch(10_000_000, 1025),
            Err(ScheduleError::InvalidBatchSize)
        );
    }

    #[test]
    fn display_interp_exact_integer_refresh_rates_and_pga_lerp() {
        assert_eq!(DisplayInterp::refresh_alpha_q16(60, 0).unwrap(), 0);
        assert_eq!(DisplayInterp::refresh_alpha_q16(60, 1).unwrap(), 21_845);
        assert_eq!(DisplayInterp::refresh_alpha_q16(60, 2).unwrap(), 43_690);
        assert_eq!(DisplayInterp::refresh_alpha_q16(60, 3).unwrap(), 0);
        assert_eq!(DisplayInterp::refresh_alpha_q16(120, 3).unwrap(), 32_768);
        assert_eq!(DisplayInterp::refresh_alpha_q16(240, 6).unwrap(), 32_768);
        assert_eq!(
            DisplayInterp::refresh_alpha_q16(0, 0),
            Err(ScheduleError::Bridge(Error::Timebase))
        );

        assert_eq!(
            DisplayInterp::alpha_q16(50_000, 100_000, 75_000).unwrap(),
            32_768
        );
        assert_eq!(
            DisplayInterp::alpha_q16(50_000, 100_000, 49_999),
            Err(ScheduleError::Bridge(Error::Regression))
        );
        assert_eq!(DisplayInterp::lerp_q16(100, 300, 0), 100);
        assert_eq!(DisplayInterp::lerp_q16(100, 300, 32_768), 200);
        assert_eq!(DisplayInterp::lerp_q16(100, 300, ONE), 300);
        assert_eq!(DisplayInterp::lerp_q16(300, 100, 32_768), 200);
    }
}
