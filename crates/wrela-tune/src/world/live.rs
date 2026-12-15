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
