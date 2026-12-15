//! A pause is an exact checked prefix, including an attempted transition that
//! failed a postcondition. No sizes, acknowledgements or tick counts from a
//! file control allocation, replay, or authority to resume.
use super::{Live, OracleWorker, Plan};
use serde::Serialize;
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use wrela_host::fnv1a_64;

const MAGIC: &[u8; 8] = b"WRELAPA1";
const PAGE_BYTES: NonZeroUsize = NonZeroUsize::new(4096 * 4).unwrap();

#[derive(Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct RestoreCost {
    replayed_candidates: u32,
    pages: usize,
    frame_bytes: usize,
    largest_page: usize,
    archive_bytes: usize,
}

enum Codec<'a> {
    Save(&'a mut dyn Write),
    Check(&'a mut dyn Read),
}

fn identical(expected: &[u8], received: &[u8], digest: impl Fn(&[u8]) -> u64) -> bool {
    digest(expected) == digest(received) && expected == received
}

impl Codec<'_> {
    fn exact(&mut self, field: &str, expected: &[u8]) -> Result<(), String> {
        match self {
            Self::Save(w) => w.write_all(expected).map_err(|e| e.to_string())?,
            Self::Check(r) => {
                let mut scratch = [0u8; 4096];
                for want in expected.chunks(scratch.len()) {
                    let actual = &mut scratch[..want.len()];
                    r.read_exact(actual)
                        .map_err(|e| format!("reading {field}: {e}"))?;
                    if actual != want {
                        return Err(format!("incompatible archive {field}"));
                    }
                }
            }
        }
        Ok(())
    }

    fn record(&mut self, field: &str, data: &[u8]) -> Result<usize, String> {
        self.exact(field, &(data.len() as u64).to_le_bytes())?;
        self.exact(field, data)?;
        Ok(8 + data.len())
    }
}

impl<'a> Live<'a> {
    pub fn attempts(&self) -> u32 {
        self.tick() + u32::from(self.stop().is_some_and(|s| s.rejected))
    }

    /// Callers supply their own temporary sink. A partial write is never a valid pause.
    pub fn save(&self, sink: &mut dyn Write) -> Result<RestoreCost, String> {
        let mut codec = Codec::Save(sink);
        let mut cost = self.config(&mut codec, self.attempts())?;
        self.frame(&mut codec, &mut cost, &mut [])?;
        Ok(cost)
    }

    /// One frame of a diagnostic trace. Compare the stop and monitor as
    /// well as every ABI byte. The trace reader owns the final EOF check.
    pub fn trace_frame(&self, sink: &mut dyn Write) -> Result<(), String> {
        self.frame(&mut Codec::Save(sink), &mut RestoreCost::default(), &mut [])
    }

    pub fn compare_frame(&self, source: &mut dyn Read) -> Result<(), String> {
        let mut data = vec![0; self.world.memory.len()];
        self.frame(
            &mut Codec::Check(source),
            &mut RestoreCost::default(),
            &mut data,
        )
    }

    /// Reconstruct the reference history before returning ownership of even
    /// one loaded page. The independently supplied prefix must have exactly
    /// the same sequence of ordered stops, including all rejected candidates.
    pub fn restore(
        worker: &'a mut OracleWorker,
        plan: Plan<'a>,
        attempts: u32,
        controls: &[u32],
        source: &mut dyn Read,
    ) -> Result<(Self, RestoreCost), String> {
        Self::restore_checked(worker, plan, attempts, controls, source, |_| Ok(()))
    }

    /// Long replays are cancellable at every candidate boundary. The
    /// callback cannot change a checked frame or select a different tape.
    pub fn restore_checked(
        worker: &'a mut OracleWorker,
        plan: Plan<'a>,
        attempts: u32,
        controls: &[u32],
        source: &mut dyn Read,
        mut check: impl FnMut(u32) -> Result<(), String>,
    ) -> Result<(Self, RestoreCost), String> {
        if attempts > plan.tape.ticks {
            return Err("pause past end of tape".into());
        }
        let mut live = Self::start(worker, plan)?;
        let mut codec = Codec::Check(source);
        let mut cost = live.config(&mut codec, attempts)?;
        let mut ack = controls.iter().copied().peekable();
        for at in 0..attempts {
            check(at)?;
            if ack.peek() == Some(&at) {
                live.acknowledge(ack.next().unwrap())?;
            }
            live.advance_one(|_, _| Ok(()))?;
            cost.replayed_candidates += 1;
        }
        if ack.peek() == Some(&attempts) {
            live.acknowledge(ack.next().unwrap())?;
        }
        if ack.next().is_some() {
            return Err("unused or unordered acknowledgement".into());
        }
        let mut staged = vec![0; live.world.memory.len()];
        live.frame(&mut codec, &mut cost, &mut staged)?;
        if source.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
            return Err("trailing bytes after final page".into());
        }
        live.world.memory = staged;
        Ok((live, cost))
    }

    fn config(&self, codec: &mut Codec<'_>, attempts: u32) -> Result<RestoreCost, String> {
        codec.exact("version", MAGIC)?;
        codec.exact("boundary", &attempts.to_le_bytes())?;
        let mut cost = RestoreCost {
            archive_bytes: MAGIC.len() + 4,
            ..RestoreCost::default()
        };
        cost.archive_bytes += codec.record("source", self.plan.linked)?;
        cost.archive_bytes += codec.record("dependencies", self.plan.dependencies)?;
        cost.archive_bytes += codec.record("manifest", self.world.manifest.canonical())?;
        let config = serde_json::to_vec(&(self.plan.tape, self.plan.detectors))
            .map_err(|e| e.to_string())?;
        cost.archive_bytes += codec.record("tape or detectors", &config)?;
        Ok(cost)
    }

    fn frame(
        &self,
        codec: &mut Codec<'_>,
        cost: &mut RestoreCost,
        staged: &mut [u8],
    ) -> Result<(), String> {
        let obs = self.world.observations();
        let monitor = serde_json::to_vec(&(
            self.tick(),
            &self.monitor,
            &obs["lawHistory"],
            &obs["probes"],
        ))
        .map_err(|e| e.to_string())?;
        cost.archive_bytes += codec.record("monitor", &monitor)?;
        for span in self.world.manifest.persistent_pages(PAGE_BYTES) {
            if span.start != cost.frame_bytes || span.len() > PAGE_BYTES.get() {
                return Err("noncontiguous page projection".into());
            }
            cost.frame_bytes = span.end;
            cost.largest_page = cost.largest_page.max(span.len());
            cost.pages += 1;
            cost.archive_bytes += 16 + span.len();
            codec.exact("page offset", &(span.start as u64).to_le_bytes())?;
            codec.exact("page length", &(span.len() as u64).to_le_bytes())?;
            let expected = &self.world.memory[span.clone()];
            match codec {
                Codec::Save(w) => w.write_all(expected).map_err(|e| e.to_string())?,
                Codec::Check(r) => {
                    let page = &mut staged[span.clone()];
                    r.read_exact(page)
                        .map_err(|e| format!("page {}: {e}", span.start))?;
                    if !identical(expected, page, fnv1a_64) {
                        return Err(format!("changed page at frame offset {}", span.start));
                    }
                }
            }
        }
        if cost.frame_bytes != self.world.memory.len() {
            return Err("incomplete frame".into());
        }
        Ok(())
    }
}

#[test]
fn equal_digest_does_not_accept_changed_page() {
    let expected = [0u8; PAGE_BYTES.get()];
    let mut actual = expected;
    actual[PAGE_BYTES.get() - 1] = 1;
    assert!(!identical(&expected, &actual, |_| 0));
    assert!(identical(&expected, &expected, |_| 0));
}
