//! Tick-indexed input delivery. Events at t precede the transition to t+1.
use super::World;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Tape {
    version: u32,
    pub ticks: u32,
    pub events: Vec<Event>,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub at: u32,
    pub channel: String,
    pub bytes: Vec<u8>,
}

impl Tape {
    pub fn batch(&self, at: u32) -> &[Event] {
        let es = &self.events;
        &es[es.partition_point(|e| e.at < at)..es.partition_point(|e| e.at <= at)]
    }

    pub fn validate(&self, ticks: Option<u32>, mode: &str) -> Result<(), String> {
        if self.version != 1 || self.ticks == 0 || ticks.is_some_and(|v| v != self.ticks) {
            return Err("invalid tape version or mismatched tick count".into());
        }
        let mut previous = 0;
        for (i, e) in self.events.iter().enumerate() {
            if e.at < previous || e.at >= self.ticks || e.channel.is_empty() {
                return Err(format!("invalid or unordered input at event {i}"));
            }
            if mode == "tiled" && e.at % 2 == 1 {
                return Err(format!(
                    "input at tick {} would arrive inside a paired dispatch",
                    e.at
                ));
            }
            previous = e.at;
        }
        Ok(())
    }
}

/// Preserve source order for simultaneous events, including repeated pushes
/// on a single channel. Never coalesce or discard a failed delivery.
pub fn deliver<'a>(
    tape: Option<&'a Tape>,
    at: u32,
    world: &mut World<'_>,
) -> Result<&'a [Event], String> {
    let Some(tape) = tape else { return Ok(&[]) };
    let group = tape.batch(at);
    for e in group {
        let ok = world
            .push_channel(&e.channel, &e.bytes)
            .map_err(|why| format!("input {} at tick {at}: {why}", e.channel))?;
        if !ok {
            return Err(format!("input {} full at tick {at}", e.channel));
        }
    }
    Ok(group)
}
