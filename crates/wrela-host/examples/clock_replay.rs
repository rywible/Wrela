//! Exercise the real V2 transition under alternative clock schedules.
//! Each sample compares all canonical bytes. No hashes substitute for equality.
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod native {
    use serde_json::Value;
    use std::{
        fmt::Write,
        fs,
        path::Path,
        time::{Duration, Instant},
    };
    use wrela_host::{
        raw_clock as raw,
        time_bridge::{Control, Pacer, Timebase, ONE},
        CartridgeManifest, ModuleCache, WrelaInstance,
    };

    const SCALE: u128 = 2400;
    const LIMIT: u32 = i32::MAX as u32;
    const JITTER: u64 = 2000;
    const RATES: [u32; 25] = [
        1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24, 25, 30, 32, 40, 48, 50, 60, 64, 75, 80, 96,
        100,
    ];

    fn rate(k: usize) -> u32 {
        let x = k % 48;
        RATES[x.min(48 - x)] * ONE
    }

    fn same(a: &WrelaInstance, b: &WrelaInstance) -> bool {
        a.state() == b.state()
            && a.input() == b.input()
            && a.output() == b.output()
            && a.table() == b.table()
    }

    struct SnapshotBuf {
        step: usize,
        state: Vec<u8>,
        input: Vec<u8>,
        output: Vec<u8>,
        table: Vec<u8>,
    }

    impl SnapshotBuf {
        fn new(world: &WrelaInstance) -> Self {
            Self {
                step: 0,
                state: vec![0; world.state().len()],
                input: vec![0; world.input().len()],
                output: vec![0; world.output().len()],
                table: vec![0; world.table().len()],
            }
        }

        fn capture(&mut self, step: usize, world: &WrelaInstance) {
            self.step = step;
            self.state.copy_from_slice(world.state());
            self.input.copy_from_slice(world.input());
            self.output.copy_from_slice(world.output());
            self.table.copy_from_slice(world.table());
        }

        fn matches(&self, reference: &WrelaInstance) -> bool {
            self.state == reference.state()
                && self.input == reference.input()
                && self.output == reference.output()
                && self.table == reference.table()
        }
    }

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<_> = std::env::args().collect();
        let [_, file, out, steps, kind] = args.as_slice() else {
            return Err("expected FILE.wasm OUTPUT STEPS counter|wall".into());
        };
        let ticks = steps.parse::<usize>()?;
        if !(4..=100000).contains(&ticks) {
            return Err("outside replay range".into());
        }
        let wall = match kind.as_str() {
            "counter" => false,
            "wall" => true,
            _ => return Err("bad clock mode".into()),
        };
        let path = Path::new(file);
        let wasm = fs::read(path)?;
        let meta: Value = serde_json::from_slice(&fs::read(path.with_extension("manifest.json"))?)?;
        let state = fs::read(path.with_extension("state"))?;
        if meta["manifest"]["channels"] != serde_json::json!([]) {
            return Err("use a closed fixture".into());
        }
        let mut cache = ModuleCache::default();
        let mut create = || -> Result<WrelaInstance, String> {
            let mut m = cache
                .instantiate(
                    &wasm,
                    &meta["wasm"],
                    CartridgeManifest::parse(&meta["manifest"])?,
                )?
                .0;
            if m.state().len() != state.len() {
                return Err("bad initial layout".into());
            }
            m.state_mut().copy_from_slice(&state);
            Ok(m)
        };

        let mut timer = if wall {
            Some(raw::Timer::open()?)
        } else {
            None
        };
        let clock = if wall {
            raw::timebase()
        } else {
            Timebase::new(24_000_000, 1).unwrap()
        };
        let (num, den) = clock.frequency();
        let sample = if wall {
            raw::cross_check(|| std::thread::sleep(Duration::from_millis(20)))?
        } else {
            raw::Sample {
                counts: 1_200_000,
                reference_us: 50_000,
                uncertainty_us: 0,
            }
        };
        let tolerance = if wall { sample.uncertainty_us + 5 } else { 0 };
        if !clock.calibrated(sample.counts, sample.reference_us, tolerance) {
            return Err("failed clock cross-check".into());
        }
        let folder = Path::new(out);
        fs::create_dir_all(folder)?;
        let mut misses = Vec::new();
        let mut times = Vec::new();
        for (i, name) in ["realtime", "hundred", "variable"].iter().enumerate() {
            let mut trace = String::new();
            let initial = if i == 1 { 100 * ONE } else { ONE };
            let mut reference = create()?;
            let world = &mut create()?;
            // A fresh instance for each run makes the unpaced comparison
            // independent of the implementation of pause and clock credit.
            if !same(world, &reference) {
                return Err("different initial memories".into());
            }
            // In wall mode, verify every committed byte on a dedicated thread
            // with recycled buffers so unpaced reference stepping never stalls
            // the paced thread's release deadlines.
            let mut async_verifier = if wall {
                let (work_tx, work_rx) = std::sync::mpsc::channel::<SnapshotBuf>();
                let (free_tx, free_rx) = std::sync::mpsc::channel::<SnapshotBuf>();
                for _ in 0..64 {
                    let _ = free_tx.send(SnapshotBuf::new(world));
                }
                let run_name = (*name).to_owned();
                let handle = std::thread::spawn(move || -> Result<(), String> {
                    for snap in work_rx {
                        reference
                            .step_v2(u64::MAX)
                            .map_err(|e| format!("reference step failed in {run_name}: {e}"))?;
                        if !snap.matches(&reference) {
                            return Err(format!(
                                "different committed bytes in {run_name} at {}",
                                snap.step
                            ));
                        }
                        let _ = free_tx.send(snap);
                    }
                    Ok(())
                });
                Some((work_tx, free_rx, handle, None::<WrelaInstance>))
            } else {
                Some((
                    std::sync::mpsc::channel().0,
                    std::sync::mpsc::channel().1,
                    std::thread::spawn(|| Ok(())),
                    Some(reference),
                ))
            };
            let start = Instant::now();
            let origin = if wall { raw::read()? } else { 77 };
            writeln!(
                trace,
                "1 {origin} {num} {den} {} {} {} {JITTER} {LIMIT} {SCALE} {initial} {ticks}",
                sample.counts, sample.reference_us, tolerance
            )?;
            let mut pacer = Pacer::from_clock(clock, origin, initial, JITTER).unwrap();
            let mut gap_counts = 0;
            let mut late = 0;
            let mut count = origin;
            let mut deadline = 0u128;

            for k in 0..ticks {
                if i == 2 && k == ticks / 2 {
                    let hold = pacer.deadline();
                    let mut pause_snap = SnapshotBuf::new(world);
                    pause_snap.capture(k, world);
                    let before = if wall { raw::read()? } else { count };
                    pacer.pause(before).unwrap();
                    let after = if wall { raw::read()? } else { before + 41 };
                    assert_eq!(pacer.poll(after).unwrap(), None);
                    let Control::Resume(f) = pacer.resume(after).unwrap() else {
                        unreachable!()
                    };
                    gap_counts += after - before;
                    writeln!(
                        trace,
                        "2 {before} {after} {} {}",
                        f.gamma_q16, f.pause_gap_us
                    )?;
                    if hold != pacer.deadline() || !pause_snap.matches(world) {
                        return Err("pause changed state or credit".into());
                    }
                    if let Some((_, _, _, Some(ref sync_ref))) = async_verifier {
                        if !same(world, sync_ref) {
                            return Err("pause diverged from reference".into());
                        }
                    }
                }
                let g = if i == 2 { rate(k) } else { initial };
                let period = 50_000u128 * SCALE * u128::from(ONE);
                if period % u128::from(g) != 0 {
                    return Err("rate outside palette".into());
                }
                deadline += period / u128::from(g);
                let target = origin
                    + gap_counts
                    + u64::try_from(
                        (deadline * u128::from(num)).div_ceil(SCALE * 1_000_000 * u128::from(den)),
                    )?;
                count = target;
                if wall {
                    count = timer.as_mut().ok_or("missing timer")?.wait_until(target)?;
                } else if pacer.poll_rate(target - 1, g, LIMIT).unwrap().is_some() {
                    return Err("released one count early".into());
                }
                let f = pacer
                    .poll_rate(count, g, LIMIT)
                    .unwrap()
                    .ok_or("late release")?;
                world.step_v2(u64::MAX)?;
                let completion = if wall { raw::read()? } else { count };
                let missed = pacer.slipped(completion).unwrap();
                late += usize::from(missed);
                if let Some((ref work_tx, ref free_rx, _, ref mut sync_ref)) = async_verifier {
                    if let Some(ref mut r) = sync_ref {
                        r.step_v2(u64::MAX)?;
                        if !same(world, r) {
                            return Err(
                                format!("different committed bytes in {name} at {}", k + 1).into(),
                            );
                        }
                    } else {
                        let mut snap = free_rx
                            .try_recv()
                            .unwrap_or_else(|_| SnapshotBuf::new(world));
                        snap.capture(k + 1, world);
                        work_tx
                            .send(snap)
                            .map_err(|_| format!("reference verifier exited early in {name}"))?;
                    }
                }
                let (us, credit) = pacer.deadline();
                let (p, q) = credit.fraction();
                if SCALE % q != 0 || u128::from(us) * SCALE + p * (SCALE / q) != deadline {
                    return Err("inexact deadline".into());
                }
                writeln!(
                    trace,
                    "0 {completion} {} {} {} {us} {p} {q} {} {count}",
                    f.human_dt_us,
                    f.gamma_q16,
                    f.gamma_dot_q16,
                    u8::from(missed)
                )?;
            }
            if let Some((work_tx, _free_rx, handle, _)) = async_verifier.take() {
                drop(work_tx);
                handle
                    .join()
                    .map_err(|_| format!("reference verifier panicked in {name}"))?
                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            }
            times.push(start.elapsed().as_micros());
            misses.push(late);
            fs::write(folder.join(format!("{name}.clock")), trace)?;
        }
        println!(
            "{}",
            serde_json::json!({"clock":if wall{raw::NAME}else{"logical 24 MHz test vector"},
            "checkedStepsPerRun":ticks,"runs":3,"stateBytes":state.len(),"misses":misses,
            "elapsedUs":times,"jitterUs":JITTER,"sampleCounts":sample.counts,
            "sampleReferenceUs":sample.reference_us,"sampleToleranceUs":tolerance})
        );
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    return native::run();
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    Err("raw clock adapter unavailable".into())
}
