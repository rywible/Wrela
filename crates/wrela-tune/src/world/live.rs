//! Verified single-step continuation. Diagnostic execution may run past a
//! failed invariant. This interface publishes only complete accepted frames.
mod archive;

use super::{
    tape::{self, Event, Tape},
    OracleWorker, World,
};
pub use archive::RestoreCost;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Detector {
    pub probe: String,
    pub min: i64,
    pub run: u32,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Stop {
    pub event_id: u32,
    pub rejected: bool,
    pub reasons: Vec<String>,
}

#[derive(Default, Serialize)]
struct Monitor {
    runs: Vec<u32>,
    controls: Vec<u32>,
    stop: Option<Stop>,
}

impl Monitor {
    fn inspect(
        &self,
        detectors: &[Detector],
        values: &Value,
    ) -> Result<(Vec<u32>, Vec<String>), String> {
        let mut runs = Vec::with_capacity(detectors.len());
        let mut crossed = Vec::new();
        for (d, old) in detectors.iter().zip(&self.runs) {
            let sample = values[&d.probe]
                .as_i64()
                .ok_or_else(|| format!("non-integral detector probe {}", d.probe))?;
            // Saturate while true. Only a negative sample rearms a crossing.
            let count = if sample < d.min {
                0
            } else {
                old.saturating_add(1).min(d.run)
            };
            if *old < d.run && count == d.run {
                crossed.push(format!("probe/{}", d.probe));
            }
            runs.push(count);
        }
        Ok((runs, crossed))
    }

    fn acknowledge(&mut self, id: u32) -> Result<(), String> {
        let stop = self.stop.as_ref().ok_or("no stop to acknowledge")?;
        if stop.rejected || id != stop.event_id {
            return Err("invariant failure or wrong stop identity".into());
        }
        self.controls.push(id);
        self.stop = None;
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Plan<'a> {
    pub linked: &'a [u8],
    /// Exact original inputs and options, provided by the linker caller.
    pub dependencies: &'a [u8],
    pub tape: &'a Tape,
    pub detectors: &'a [Detector],
}

pub struct Live<'a> {
    plan: Plan<'a>,
    world: World<'a>,
    monitor: Monitor,
}

/// Observation of a single accepted forward transition in this live
/// continuation. It is not serialized, has no motor or private values, and
/// cannot authorize a command or an effect in another continuation.
#[must_use]
pub struct CommitReceipt<'a> {
    boundary: u64,
    // A receipt cannot outlive this particular immutable post-commit borrow.
    _current: std::marker::PhantomData<&'a ()>,
}

impl CommitReceipt<'_> {
    pub fn boundary(&self) -> u64 {
        self.boundary
    }
}

fn licensed_successor(elapsed: u64, tape_end: u32) -> Result<u64, String> {
    let next = elapsed.checked_add(1).ok_or("logical commit overflow")?;
    if next > u64::from(tape_end) {
        return Err("end of licensed tape".into());
    }
    Ok(next)
}

impl<'a> Live<'a> {
    pub fn start(worker: &'a mut OracleWorker, plan: Plan<'a>) -> Result<Self, String> {
        plan.tape.validate(None, "hardware")?;
        let world = World::load_checked(worker, plan.linked)?;
        if world.observations()["ok"] != true {
            return Err("invalid initial state".into());
        }
        let mut previous = "";
        for d in plan.detectors {
            if d.run == 0 || d.probe.as_str() <= previous || !world.read_probe(&d.probe)?.is_i64() {
                return Err(
                    "expected sorted, unique, integral probes with positive run lengths".into(),
                );
            }
            previous = &d.probe;
        }
        let monitor = Monitor {
            runs: vec![0; plan.detectors.len()],
            ..Monitor::default()
        };
        Ok(Self {
            plan,
            world,
            monitor,
        })
    }

    pub fn world(&self) -> &World<'a> {
        &self.world
    }
    pub fn tick(&self) -> u32 {
        self.world.elapsed as u32
    }
    pub fn stop(&self) -> Option<&Stop> {
        self.monitor.stop.as_ref()
    }
    pub fn acknowledge(&mut self, id: u32) -> Result<(), String> {
        self.monitor.acknowledge(id)
    }

    /// The callback may stage private replicas for comparison. It must never
    /// publish them. Discard them on any error or rejected postcondition.
    pub fn advance_one(
        &mut self,
        verify: impl FnOnce(&[Event], &World<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.stop().is_some() {
            return Err("sealed continuation".into());
        }
        let at = self.tick();
        if at >= self.plan.tape.ticks {
            return Err("end of licensed tape".into());
        }
        let previous = (
            self.world.memory.clone(),
            self.world.observations.clone(),
            self.world.elapsed,
        );
        let check = self.candidate(at, verify);
        if check.is_err() || self.stop().is_some_and(|s| s.rejected) {
            (
                self.world.memory,
                self.world.observations,
                self.world.elapsed,
            ) = previous;
        }
        check
    }

    /// Return at most one receipt, after the ordinary candidate verifier and
    /// all acceptance checks have run. Restore uses `advance_one`, so validating
    /// archived history never produces a fresh receipt for it.
    pub fn advance_receipted(
        &mut self,
        verify: impl FnOnce(&[Event], &World<'_>) -> Result<(), String>,
    ) -> Result<Option<CommitReceipt<'_>>, String> {
        let before = self.world.elapsed;
        let expected = licensed_successor(before, self.plan.tape.ticks)?;
        self.advance_one(verify)?;
        if self.world.elapsed == before {
            return Ok(None);
        }
        if self.world.elapsed != expected {
            return Err("not one accepted forward transition".into());
        }
        Ok(Some(CommitReceipt {
            boundary: expected,
            _current: std::marker::PhantomData,
        }))
    }

    fn candidate(
        &mut self,
        at: u32,
        verify: impl FnOnce(&[Event], &World<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let messages = tape::deliver(Some(self.plan.tape), at, &mut self.world)?;
        let next = self.world.cross_check(1)?;
        if next["checkedSteps"] != 1
            || next["scheduledParSteps"] != 1
            || next["elapsedSteps"] != at + 1
            || next["referenceKernels"] != serde_json::json!([])
        {
            return Err(format!(
                "incomplete scheduled comparison at step {}",
                at + 1
            ));
        }
        let (runs, mut reasons) = self.monitor.inspect(self.plan.detectors, &next["probes"])?;
        let rejected = next["ok"] != true;
        for (name, law) in next["lawMonitor"]
            .as_object()
            .ok_or("missing law monitor")?
        {
            if !law["firstFailedStep"].is_null() || next["laws"][name] == false {
                reasons.push(format!("law/{name}"));
            }
        }
        if rejected && !reasons.iter().any(|r| r.starts_with("law/")) {
            return Err("failed invariant without evidence".into());
        }
        verify(messages, &self.world)?;
        if !rejected {
            self.monitor.runs = runs;
        }
        if !reasons.is_empty() {
            reasons.sort();
            self.monitor.stop = Some(Stop {
                event_id: at + 1,
                rejected,
                reasons,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn receipt_boundaries_use_unwrapped_elapsed_and_licensed_horizon() {
        let last = u64::from(u32::MAX);
        assert_eq!(licensed_successor(last - 1, u32::MAX), Ok(last));
        assert!(licensed_successor(last, u32::MAX).is_err());
        assert!(licensed_successor(last + 1, u32::MAX).is_err());
        assert!(licensed_successor(u64::MAX, u32::MAX).is_err());
    }

    #[test]
    fn crossing_depends_on_incoming_run_and_requires_rearming() {
        let detectors = [Detector {
            probe: "signal".into(),
            min: 1,
            run: 1001,
        }];
        let mut m = Monitor {
            runs: vec![0],
            ..Monitor::default()
        };
        let mut inspect = |n, signal| {
            let mut hits = Vec::new();
            for offset in 1..=n {
                let (runs, reasons) = m.inspect(&detectors, &json!({"signal":signal})).unwrap();
                if !reasons.is_empty() {
                    hits.push(offset);
                }
                m.runs = runs;
            }
            hits
        };
        assert!(inspect(600, 1).is_empty());
        assert_eq!(inspect(401, 1), [401]);
        assert!(inspect(1100, 1).is_empty());
        assert!(inspect(1, 0).is_empty());
        assert!(inspect(600, 1).is_empty());
        assert!(inspect(1, -1).is_empty());
        assert!(inspect(401, 1).is_empty());
        assert_eq!(inspect(600, 1), [600]);
    }
}
