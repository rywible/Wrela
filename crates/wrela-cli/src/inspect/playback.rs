//! Tick-indexed input delivery and byte-for-byte replay capture.
//! A message is delivered before advancing from tick t to tick t+1.
use super::{simulate_observed, OracleWorker, World};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
pub(super) use wrela_tune::world::tape::{deliver, Tape};

// Publish a trace only after the final verified boundary. Each record is
// raw state, input, output in ABI order, starting with the initial state.
// Byte counts are in the manifest and returned to the caller.
pub(super) struct Capture {
    pub(super) sink: BufWriter<std::fs::File>,
    temp: Option<PathBuf>,
}
impl Capture {
    pub(super) fn new(target: &Path) -> std::io::Result<Self> {
        let mut name = target.as_os_str().to_owned();
        name.push(format!(".trace-{}.part", std::process::id()));
        let temp = PathBuf::from(name);
        let sink = BufWriter::new(std::fs::File::create_new(&temp)?);
        Ok(Self {
            sink,
            temp: Some(temp),
        })
    }
    pub(super) fn frame(&mut self, world: &World<'_>) -> std::io::Result<()> {
        self.sink.write_all(world.state())?;
        self.sink.write_all(world.input())?;
        self.sink.write_all(world.output())
    }
    pub(super) fn reopen(&mut self) -> std::io::Result<std::io::BufReader<std::fs::File>> {
        self.sink.flush()?;
        let path = self.temp.as_ref().expect("private capture");
        Ok(std::io::BufReader::new(std::fs::File::open(path)?))
    }

    pub(super) fn publish(mut self, path: &Path) -> std::io::Result<()> {
        self.sink.flush()?;
        std::fs::rename(self.temp.as_ref().expect("unpublished trace"), path)?;
        self.temp = None;
        Ok(())
    }
}
impl Drop for Capture {
    fn drop(&mut self) {
        if let Some(temp) = self.temp.take() {
            let _ = std::fs::remove_file(temp);
        }
    }
}

pub(super) fn replay<'a>(
    worker: &'a mut OracleWorker,
    source: &'a [u8],
    tape_path: &Path,
    trace: Option<&Path>,
    ticks: Option<u32>,
    verify: Option<&str>,
) -> Result<(serde_json::Value, World<'a>), Box<dyn std::error::Error>> {
    let mode = verify.ok_or("--tape needs --verify par, wasm, hardware or tiled")?;
    let bytes = std::fs::read(tape_path)?;
    let tape: Tape = serde_json::from_slice(&bytes)?;
    tape.validate(ticks, mode)?;
    let mut capture = trace.map(Capture::new).transpose()?;
    let mut next = 0u64;
    let (mut report, world) = simulate_observed(
        worker,
        source,
        tape.ticks,
        Some(mode),
        &mut None,
        None,
        Some(&tape),
        |step, w| {
            if next != step as u64 {
                return Err(format!("unexpected trace boundary {step}, expected {next}"));
            }
            if let Some(c) = &mut capture {
                c.frame(w).map_err(|e| e.to_string())?;
            }
            next += 1;
            Ok(())
        },
    )?;
    if next != u64::from(tape.ticks) + 1 {
        return Err("missing tape boundaries".into());
    }
    let record = world.state().len() + world.input().len() + world.output().len();
    report["replay"] = serde_json::json!({
        "sourceHash":wrela_host::fnv1a_64(source),
        "tapeHash":format!("{:016x}",wrela_host::fnv1a_64(&bytes)),
        "events":tape.events.len(), "boundaries":next, "bytesPerBoundary":record
    });
    if let (Some(c), Some(path)) = (capture, trace) {
        c.publish(path)?;
    }
    Ok((report, world))
}
