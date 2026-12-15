//! The native audit clock. Keep the OS-provided nanosecond counts, including
//! any suspend gap included by this platform, until a recorded pause removes
//! a count interval. Do not infer suspension from a large scheduling miss.
use crate::time_bridge::Timebase;
use std::io;
use std::time::Instant;

pub const NAME: &str = "CLOCK_MONOTONIC_RAW";

pub fn timebase() -> Timebase {
    Timebase::new(1_000_000_000, 1).expect("valid nanosecond clock")
}

pub fn read() -> io::Result<u64> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime writes one fully allocated, correctly aligned
    // timespec. The return status is checked before using either field.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_RAW, &mut t) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if !(0..1_000_000_000).contains(&t.tv_nsec) {
        return Err(io::Error::other("invalid nanoseconds"));
    }
    u64::try_from(t.tv_sec)
        .ok()
        .and_then(|v| v.checked_mul(1_000_000_000))
        .and_then(|v| v.checked_add(t.tv_nsec as u64))
        .ok_or_else(|| io::Error::other("raw count outside u64"))
}

/// Local cross-check only. The system clocks may share a physical source.
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    pub counts: u64,
    pub reference_us: u64,
    pub uncertainty_us: u64,
}

pub fn cross_check(observe: impl FnOnce()) -> io::Result<Sample> {
    let start = Instant::now();
    let first = read()?;
    let after_start = Instant::now();
    observe();
    let before_end = Instant::now();
    let last = read()?;
    let end = Instant::now();
    let outer = end.duration_since(start).as_micros();
    let inner = before_end.duration_since(after_start).as_micros();
    Ok(Sample {
        counts: last
            .checked_sub(first)
            .ok_or_else(|| io::Error::other("raw clock regressed"))?,
        reference_us: u64::try_from(inner).map_err(|_| io::Error::other("interval overflow"))?,
        uncertainty_us: u64::try_from(outer - inner + 1)
            .map_err(|_| io::Error::other("uncertainty overflow"))?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counts_are_monotone_and_match_nanosecond_scale() {
        let sample = cross_check(|| {
            let begin = Instant::now();
            let mut last = read().unwrap();
            while begin.elapsed().as_millis() < 4 {
                let count = read().unwrap();
                assert!(last <= count);
                last = count;
            }
        })
        .unwrap();
        eprintln!("{} {sample:?}", NAME);
        assert!(timebase().calibrated(
            sample.counts,
            sample.reference_us,
            sample.uncertainty_us + 2
        ));
        assert!(!Timebase::new(24_000_000, 1).unwrap().calibrated(
            sample.counts,
            sample.reference_us,
            sample.uncertainty_us + 2
        ));
    }
}

/// Per-pacer wait handle. The timer is only a wakeup hint. The raw
/// observation below decides whether a deadline has been reached.
pub struct Timer {
    #[cfg(target_os = "macos")]
    queue: std::os::fd::OwnedFd,
}

impl Timer {
    pub fn open() -> io::Result<Self> {
        #[cfg(target_os = "macos")]
        let queue = {
            use std::os::fd::FromRawFd;
            // SAFETY: a successful call returns a new, owned descriptor.
            let fd = unsafe { libc::kqueue() };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: exactly one OwnedFd takes ownership of the new queue.
            unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) }
        };
        Ok(Self {
            #[cfg(target_os = "macos")]
            queue,
        })
    }

    #[cfg(target_os = "macos")]
    fn wait_ns(&self, ns: u64) -> io::Result<()> {
        use std::os::fd::AsRawFd;
        let timer = libc::kevent64_s {
            ident: 1,
            filter: libc::EVFILT_TIMER,
            flags: libc::EV_ADD | libc::EV_ONESHOT,
            fflags: libc::NOTE_NSECONDS | libc::NOTE_CRITICAL,
            data: ns.min(i64::MAX as u64) as i64,
            udata: 0,
            ext: [0; 2],
        };
        let mut out = timer;
        // SAFETY: one initialized input and one distinct output remain
        // alive on this thread for the duration of the blocking call.
        let n = unsafe {
            libc::kevent64(
                self.queue.as_raw_fd(),
                &timer,
                1,
                &mut out,
                1,
                0,
                std::ptr::null(),
            )
        };
        if n < 0 {
            let e = io::Error::last_os_error();
            return if e.kind() == io::ErrorKind::Interrupted {
                Ok(())
            } else {
                Err(e)
            };
        }
        if n != 1 || out.flags & libc::EV_ERROR != 0 || out.filter != timer.filter || out.ident != 1
        {
            return Err(io::Error::other("invalid clock wakeup"));
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn wait_ns(&self, ns: u64) -> io::Result<()> {
        std::thread::sleep(std::time::Duration::from_nanos(ns));
        Ok(())
    }

    pub fn wait_until(&mut self, target: u64) -> io::Result<u64> {
        loop {
            let now = read()?;
            if now >= target {
                return Ok(now);
            }
            let ns = target - now;
            if ns > 125_000 {
                self.wait_ns(ns - 75_000)?;
            } else {
                std::hint::spin_loop();
            }
        }
    }
}
