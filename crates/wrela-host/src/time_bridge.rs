//! S2. Schedule fixed 50 ms proper ticks without exposing wall time to a world.
//! The browser links the same arithmetic as the native host.
pub const BASE_US: u64 = 50_000;
pub const ONE: u32 = 65_536;
const C: u128 = BASE_US as u128 * ONE as u128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    ZeroRate,
    Timebase,
    InvalidCredit,
    PrecisionLimit,
    Acceleration,
    Regression,
    AlreadyPaused,
    Running,
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A reduced fraction of a microsecond. Exceeding the arithmetic budget
/// rejects the transaction and leaves the entry credit available for retry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Credit {
    p: u128,
    q: u128,
}

impl Default for Credit {
    fn default() -> Self {
        Self { p: 0, q: 1 }
    }
}

impl Credit {
    pub fn new(p: u128, q: u128) -> Result<Self, Error> {
        if p >= q || gcd(p, q) != 1 {
            return Err(Error::InvalidCredit);
        }
        Ok(Self { p, q })
    }

    pub fn fraction(self) -> (u128, u128) {
        (self.p, self.q)
    }

    pub fn advance(self, rate: u32, ticks: u64) -> Result<(u64, Self), Error> {
        let g = u128::from(rate);
        if g == 0 {
            return Err(Error::ZeroRate);
        }
        let total = C * u128::from(ticks);
        let common = gcd(total, g);
        let d = g / common;
        let join = gcd(self.q, d);
        let q = self.q.checked_mul(d / join).ok_or(Error::PrecisionLimit)?;
        let a = self.p * (d / join);
        let b = (total / common % d) * (self.q / join);
        // Both operands are strictly below q. Avoid overflow in a + b.
        let (carry, r) = if a >= q - b {
            (1, a - (q - b))
        } else {
            (0, a + b)
        };
        let reduce = gcd(r, q);
        let interval = u64::try_from(total / g + carry).map_err(|_| Error::PrecisionLimit)?;
        Ok((
            interval,
            Self {
                p: r / reduce,
                q: q / reduce,
            },
        ))
    }
}

/// Q16 derivative per requested second. A discontinuous rate selection
/// must be recorded separately and cannot be presented as a legal ramp.
pub fn acceleration(previous: u32, next: u32, limit: u32) -> Result<i32, Error> {
    if previous == 0 || next == 0 {
        return Err(Error::ZeroRate);
    }
    let v = (i128::from(next) - i128::from(previous)) * 1_000_000 * i128::from(previous);
    if v.unsigned_abs() > u128::from(limit) * C {
        return Err(Error::Acceleration);
    }
    i32::try_from(v.div_euclid(C as i128)).map_err(|_| Error::Acceleration)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockMode {
    Realtime,
    Burst,
    PausedResume,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeFrame {
    pub hw_tick: u64,
    pub human_dt_us: u32,
    pub gamma_q16: u32,
    pub gamma_dot_q16: i32,
    pub mode: ClockMode,
    pub pause_gap_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    Pause { at: u64 },
    Resume(TimeFrame),
    Discontinuity { at: u64, from: u32, to: u32 },
}

/// Pinned frequency as a rational number of raw counts per second.
/// Counts never pass through a per-tick rounded conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timebase {
    hz_num: u64,
    hz_den: u64,
}

impl Timebase {
    pub const MICROSECONDS: Self = Self {
        hz_num: 1_000_000,
        hz_den: 1,
    };

    pub fn new(hz_num: u64, hz_den: u64) -> Result<Self, Error> {
        if hz_num == 0 || hz_den == 0 || hz_den.checked_mul(1_000_000).is_none() {
            return Err(Error::Timebase);
        }
        Ok(Self { hz_num, hz_den })
    }

    /// Split once at the observation boundary. The remaining numerator
    /// has denominator hz_num, including for nonintegral frequencies.
    pub fn split(self, counts: u64) -> (u128, u64) {
        let value = u128::from(counts) * u128::from(1_000_000 * self.hz_den);
        let d = u128::from(self.hz_num);
        (value / d, (value % d) as u64)
    }

    pub fn frequency(self) -> (u64, u64) {
        (self.hz_num, self.hz_den)
    }

    pub fn calibrated(self, counts: u64, reference_us: u64, error_us: u64) -> bool {
        let actual = u128::from(counts) * u128::from(self.hz_den * 1_000_000);
        let scale = u128::from(self.hz_num);
        counts > 0
            && error_us < reference_us
            && actual.abs_diff(u128::from(reference_us) * scale) <= u128::from(error_us) * scale
    }
}

/// Compare exact fractions without bounding the product of their
/// denominators. Reciprocating the two residuals reverses their order.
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

/// Subtract exact pauses before converting to a human-time interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pacer {
    timebase: Timebase,
    origin: u64,
    paused_counts: u64,
    last: u64,
    deadline: u64,
    credit: Credit,
    paused_at: Option<u64>,
    rate: u32,
    previous: Option<u32>,
    jitter_us: u64,
}

impl Pacer {
    pub fn new(now: u64, rate: u32, jitter_us: u64) -> Result<Self, Error> {
        Self::from_clock(Timebase::MICROSECONDS, now, rate, jitter_us)
    }

    pub fn from_clock(
        timebase: Timebase,
        now: u64,
        rate: u32,
        jitter_us: u64,
    ) -> Result<Self, Error> {
        if rate == 0 {
            return Err(Error::ZeroRate);
        }
        Ok(Self {
            timebase,
            origin: now,
            paused_counts: 0,
            last: now,
            deadline: 0,
            credit: Credit::default(),
            paused_at: None,
            rate,
            previous: None,
            jitter_us,
        })
    }

    fn compare(
        &self,
        now: u64,
        dt: u64,
        credit: Credit,
        margin: u64,
    ) -> Result<std::cmp::Ordering, Error> {
        let elapsed = now
            .checked_sub(self.origin)
            .and_then(|n| n.checked_sub(self.paused_counts))
            .ok_or(Error::Regression)?;
        let (whole, numerator) = self.timebase.split(elapsed);
        let planned = u128::from(dt);
        let delta = planned.abs_diff(whole);
        let compare = || {
            compare_ratio(
                u128::from(numerator),
                u128::from(self.timebase.hz_num),
                credit.p,
                credit.q,
            )
        };
        Ok(match delta.cmp(&u128::from(margin)) {
            std::cmp::Ordering::Less => std::cmp::Ordering::Equal,
            std::cmp::Ordering::Greater => whole.cmp(&planned),
            std::cmp::Ordering::Equal if margin == 0 => compare(),
            std::cmp::Ordering::Equal if whole > planned => {
                compare().max(std::cmp::Ordering::Equal)
            }
            std::cmp::Ordering::Equal => compare().min(std::cmp::Ordering::Equal),
        })
    }

    /// Integer and fractional scheduled microseconds since the active origin.
    pub fn deadline(&self) -> (u64, Credit) {
        (self.deadline, self.credit)
    }

    fn monotone(&self, now: u64) -> Result<(), Error> {
        if now < self.last {
            Err(Error::Regression)
        } else {
            Ok(())
        }
    }

    pub fn pause(&mut self, now: u64) -> Result<Control, Error> {
        self.monotone(now)?;
        if self.paused_at.is_some() {
            return Err(Error::AlreadyPaused);
        }
        self.last = now;
        self.paused_at = Some(now);
        Ok(Control::Pause { at: now })
    }

    pub fn resume(&mut self, now: u64) -> Result<Control, Error> {
        self.monotone(now)?;
        let gap = now - self.paused_at.ok_or(Error::Running)?;
        let gap_us =
            u64::try_from(self.timebase.split(gap).0).map_err(|_| Error::PrecisionLimit)?;
        self.paused_counts = self
            .paused_counts
            .checked_add(gap)
            .ok_or(Error::PrecisionLimit)?;
        self.paused_at = None;
        self.last = now;
        Ok(Control::Resume(TimeFrame {
            hw_tick: now,
            human_dt_us: 0,
            gamma_q16: self.rate,
            gamma_dot_q16: 0,
            mode: ClockMode::PausedResume,
            pause_gap_us: gap_us,
        }))
    }

    /// A manual speed selection starts a new derivative segment. It leaves
    /// all accrued time and the fractional deadline intact.
    pub fn select(&mut self, now: u64, to: u32) -> Result<Control, Error> {
        self.monotone(now)?;
        if to == 0 {
            return Err(Error::ZeroRate);
        }
        if self.paused_at.is_some() {
            return Err(Error::AlreadyPaused);
        }
        let from = self.rate;
        self.last = now;
        self.rate = to;
        self.previous = None;
        Ok(Control::Discontinuity { at: now, from, to })
    }

    /// Return one due physical tick. A caller can catch up by repeating at
    /// the same reading. Polling early never advances the rational deadline.
    pub fn poll(&mut self, now: u64) -> Result<Option<TimeFrame>, Error> {
        self.poll_rate(now, self.rate, 0)
    }

    pub fn poll_rate(
        &mut self,
        now: u64,
        next: u32,
        max_accel: u32,
    ) -> Result<Option<TimeFrame>, Error> {
        self.monotone(now)?;
        if self.paused_at.is_some() {
            self.last = now;
            return Ok(None);
        }
        let dot = match self.previous {
            None if next == self.rate => 0,
            None => return Err(Error::Acceleration),
            Some(prev) => acceleration(prev, next, max_accel)?,
        };
        let (dt, credit) = self.credit.advance(next, 1)?;
        let deadline = self.deadline.checked_add(dt).ok_or(Error::PrecisionLimit)?;
        let early = self.compare(now, deadline, credit, 0)?.is_lt();
        self.last = now;
        if early {
            return Ok(None);
        }
        self.previous = Some(next);
        self.rate = next;
        self.deadline = deadline;
        self.credit = credit;
        Ok(Some(TimeFrame {
            hw_tick: now,
            human_dt_us: dt as u32,
            gamma_q16: next,
            gamma_dot_q16: dot,
            mode: if next == ONE {
                ClockMode::Realtime
            } else {
                ClockMode::Burst
            },
            pause_gap_us: 0,
        }))
    }

    /// Compare completion against the most recent rational deadline.
    /// Early and late completion both count, with strict inequality.
    pub fn slipped(&self, now: u64) -> Result<bool, Error> {
        self.monotone(now)?;
        if self.paused_at.is_some() {
            return Err(Error::AlreadyPaused);
        }
        Ok(!self
            .compare(now, self.deadline, self.credit, self.jitter_us)?
            .is_eq())
    }
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use std::cell::RefCell;

    thread_local! { static CLOCK: RefCell<Option<Pacer>> = const { RefCell::new(None) }; }

    fn clock(f: impl FnOnce(&mut Pacer) -> Result<i32, Error>) -> i32 {
        CLOCK.with(|entry| match entry.borrow_mut().as_mut() {
            Some(pacer) => f(pacer).unwrap_or_else(|e| -1 - e as i32),
            None => -100,
        })
    }

    #[no_mangle]
    pub extern "C" fn start(now: u64, rate: u32, jitter: u64) -> i32 {
        match Pacer::new(now, rate, jitter) {
            Ok(pacer) => {
                CLOCK.with(|entry| *entry.borrow_mut() = Some(pacer));
                0
            }
            Err(e) => -1 - e as i32,
        }
    }

    #[no_mangle]
    pub extern "C" fn command(now: u64, action: u32, rate: u32) -> i32 {
        clock(|p| {
            match action {
                0 => p.pause(now)?,
                1 => p.resume(now)?,
                2 => p.select(now, rate)?,
                _ => return Ok(-101),
            };
            Ok(0)
        })
    }

    #[no_mangle]
    pub extern "C" fn due(now: u64) -> i32 {
        clock(|p| Ok(i32::from(p.poll(now)?.is_some())))
    }

    #[no_mangle]
    pub extern "C" fn late(now: u64) -> i32 {
        clock(|p| {
            p.monotone(now)?;
            p.last = now;
            Ok(i32::from(p.slipped(now)?))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_denominator_and_nonzero_entry() {
        let mut credit = Credit::default();
        for (rate, want) in [3, 1, 3, 1, 3, 1]
            .into_iter()
            .zip([16666, 50000, 16667, 50000, 16667, 50000])
        {
            let (dt, next) = credit.advance(rate * ONE, 1).unwrap();
            assert_eq!(dt, want);
            credit = next;
        }
        assert_eq!(credit, Credit::default());
        let initial = Credit::new(5, 7).unwrap();
        let mut c = initial;
        let mut us = 0;
        for _ in 0..10001 {
            let (dt, next) = c.advance(u32::MAX, 1).unwrap();
            us += dt;
            c = next;
        }
        assert_eq!(initial.advance(u32::MAX, 10001).unwrap(), (us, c));
        assert_eq!(c.advance(0, 1), Err(Error::ZeroRate));
        assert_eq!(c.advance(1, 1).unwrap().0, C as u64);
        assert_eq!(
            Credit::new(1, u128::MAX).unwrap().advance(7, 1),
            Err(Error::PrecisionLimit)
        );
    }

    #[test]
    fn deadline_and_pause() {
        let mut p = Pacer::new(100, 3 * ONE, 5).unwrap();
        assert!(p.poll(16766).unwrap().is_none());
        assert_eq!(p.poll(16767).unwrap().unwrap().human_dt_us, 16666);
        assert!(!p.slipped(16771).unwrap());
        assert!(p.slipped(16772).unwrap());
        assert_eq!(p.slipped(16761), Err(Error::Regression));
        assert!(p.compare(16761, p.deadline, p.credit, 5).unwrap().is_lt());
        let c = p.credit;
        p.pause(16772).unwrap();
        assert!(p.poll(22523).unwrap().is_none());
        assert_eq!(p.resume(22522), Err(Error::Regression));
        assert!(matches!(
            p.resume(26772),
            Ok(Control::Resume(TimeFrame {
                pause_gap_us: 10000,
                ..
            }))
        ));
        assert_eq!(c, p.credit);
        assert!(p.poll(43433).unwrap().is_none());
        assert_eq!(p.poll(43434).unwrap().unwrap().human_dt_us, 16667);
        p.select(43434, ONE).unwrap();
        assert_eq!(p.poll(93434).unwrap().unwrap().gamma_dot_q16, 0);
        assert_eq!(p.credit, Credit::new(1, 3).unwrap());
    }

    #[test]
    fn ramp_and_reversal() {
        assert_eq!(
            acceleration(100 * ONE, ONE, u32::MAX),
            Err(Error::Acceleration)
        );
        assert_eq!(acceleration(ONE + 1, ONE, 21), Ok(-21));
        assert_eq!(acceleration(ONE + 1, ONE, 20), Err(Error::Acceleration));
        let mut p = Pacer::new(0, ONE, 1).unwrap();
        let mut now = 0;
        for g in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 9, 8, 7, 6, 5, 4, 3, 2]
            .into_iter()
            .cycle()
            .take(10000)
        {
            now += 50000;
            let expected = p
                .previous
                .map_or(0, |prev| acceleration(prev, g * ONE, 500 * ONE).unwrap());
            assert_eq!(
                p.poll_rate(now, g * ONE, 500 * ONE)
                    .unwrap()
                    .unwrap()
                    .gamma_dot_q16,
                expected
            );
        }
        let before = p;
        assert_eq!(p.poll_rate(now, u32::MAX, 0), Err(Error::Acceleration));
        assert_eq!(p, before);
    }
}

#[cfg(test)]
mod timebase_tests {
    use super::*;

    #[test]
    fn fractional_pause_and_counter_frequency() {
        let timebase = Timebase::new(24_000_000, 1).unwrap();
        assert!(timebase.calibrated(1_200_000, 50_000, 0));
        assert!(!timebase.calibrated(1_200_001, 50_000, 0));
        let mut p = Pacer::from_clock(timebase, 77, ONE, 0).unwrap();
        // These 41 gaps would all disappear if recorded only in whole us.
        for k in 0..41 {
            p.pause(77 + k).unwrap();
            assert!(matches!(
                p.resume(78 + k).unwrap(),
                Control::Resume(TimeFrame {
                    pause_gap_us: 0,
                    ..
                })
            ));
        }
        let at = 77 + 41 + 1_200_000;
        assert!(p.poll(at - 1).unwrap().is_none());
        assert_eq!(p.poll(at).unwrap().unwrap().human_dt_us, 50_000);
        assert!(!p.slipped(at).unwrap());
        assert!(p.slipped(at + 1).unwrap());
        let clock = Timebase::new(24_000_001, 3).unwrap();
        let mut q = Pacer::from_clock(clock, 0, 3 * ONE, 0).unwrap();
        for n in 1..=2048u64 {
            let count = (n * 24_000_001).div_ceil(180);
            assert!(q.poll(count - 1).unwrap().is_none());
            assert!(q.poll(count).unwrap().is_some());
            assert_eq!(q.slipped(count).unwrap(), n * 24_000_001 % 180 != 0);
        }
        assert_eq!(Timebase::new(0, 1), Err(Error::Timebase));
        assert_eq!(Timebase::new(1, u64::MAX), Err(Error::Timebase));
    }

    #[test]
    fn fraction_order_has_no_product_overflow() {
        let m = u128::MAX;
        assert!(compare_ratio(m - 1, m, m - 2, m - 1).is_gt());
        assert!(compare_ratio(m - 3, m - 1, m - 2, m).is_lt());
        assert!(compare_ratio(1, 3, m / 3, m).is_eq());
        for q in 1..23 {
            for d in 1..19 {
                for p in 0..q {
                    for n in 0..d {
                        assert_eq!(compare_ratio(p, q, n, d), (p * d).cmp(&(n * q)));
                    }
                }
            }
        }
    }
}
