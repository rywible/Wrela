//! One synchronous queue per entry point. Discard superseded results at
//! the comparison boundary and always restart a changed world from tick zero.
use super::{simulate, OracleClient, OracleWorker};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime},
};

type Error = Box<dyn std::error::Error>;

#[derive(PartialEq)]
struct Binary {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

fn binary(path: &Path) -> Result<Binary, Error> {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    let m = path.metadata()?;
    Ok(Binary {
        path: path.canonicalize()?,
        size: m.len(),
        modified: m.modified()?,
        #[cfg(unix)]
        identity: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()),
    })
}

// A display hash never authorizes reuse. In particular, creating a local
// std/ override changes a previously absent dependency.
#[derive(Default, PartialEq)]
struct Inputs {
    files: Vec<(PathBuf, Option<PathBuf>, Option<Vec<u8>>)>,
}

impl Inputs {
    fn record(&mut self, path: &Path, contents: Option<&[u8]>) {
        self.files.push((
            path.to_owned(),
            path.canonicalize().ok(),
            contents.map(Vec::from),
        ));
    }

    fn current(&self) -> bool {
        self.files.iter().all(|(path, resolved, expected)| {
            path.canonicalize().ok() == *resolved
                && match expected {
                    Some(bytes) => fs::read(path).is_ok_and(|b| b == *bytes),
                    None => !path.is_file(),
                }
        })
    }

    fn link(&mut self, worker: &mut OracleWorker, path: &Path) -> Result<Vec<u8>, Error> {
        let src = fs::read(path)?;
        self.record(path, Some(&src));
        let linked = worker.link_file_tracked(path, &src, |p, b| self.record(p, b))?;
        if !linked.accepted {
            return Err(linked.metadata.to_string().into());
        }
        if linked.artifact.is_empty() {
            return Err("expected a world entry point".into());
        }
        Ok(linked.artifact)
    }
}

pub(super) fn run(
    path: &Path,
    client: OracleClient,
    ticks: u32,
    verify: &str,
    events: bool,
) -> Result<bool, Error> {
    if ticks == 0
        || !matches!(verify, "par" | "wasm" | "hardware" | "tiled")
        || (verify == "tiled" && ticks % 2 != 0)
    {
        return Err(
            "watch requires a verification mode and positive ticks (even for tiled)".into(),
        );
    }
    let exe = std::env::current_exe()?;
    let cli = binary(&exe)?;
    let mut revision = binary(client.bin_path())?;
    let mut worker = client.spawn_worker()?;
    let mut device = None;
    let mut last: Option<Inputs> = None;
    let mut last_error = None;
    let mut generation = 0u64;
    loop {
        if generation != 0 {
            thread::sleep(Duration::from_millis(15));
        }
        if binary(&exe)? != cli {
            return Err("CLI changed, restart watch".into());
        }
        let next = binary(client.bin_path())?;
        if revision != next {
            worker = client.spawn_worker()?;
            revision = next;
            last = None;
            last_error = None;
        }
        if last_error.is_none() && last.as_ref().is_some_and(Inputs::current) {
            continue;
        }
        let start = Instant::now();
        let mut inputs = Inputs::default();
        let link = inputs.link(&mut worker, path);
        // On an unresolved import retry linking, including when the unchanged
        // entry point acquires a previously missing dependency.
        if let Err(err) = &link {
            let key = err.to_string();
            if last_error.as_ref() == Some(&key) && last.as_ref() == Some(&inputs) {
                continue;
            }
            last_error = Some(key);
        } else {
            last_error = None;
        }
        generation += 1;
        let mut event = json!({"generation":generation, "worker":worker.process_id(), "verify":verify, "ticks":ticks,
            "dependencies":inputs.files.iter().map(|(p,_,_)|p).collect::<Vec<_>>()});
        let result = link.and_then(|src| {
            event["linkedHash"] = format!("{:016x}", wrela_host::fnv1a_64(&src)).into();
            if events {
                println!(
                    "{}",
                    json!({"generation":generation,"worker":worker.process_id(),
                    "pending":verify,"linkedHash":event["linkedHash"]})
                );
            }
            let (result, _) = simulate(&mut worker, &src, ticks, Some(verify), &mut device)?;
            Ok(result)
        });
        if !inputs.current() || binary(client.bin_path())? != revision || binary(&exe)? != cli {
            println!("{}", json!({"generation":generation,"superseded":true}));
            last = None;
            continue;
        }
        match result {
            Ok(data) => {
                event["ok"] = data["ok"].clone();
                event["result"] = data;
            }
            Err(e) => {
                event["ok"] = false.into();
                event["error"] = e.to_string().into();
            }
        }
        event["elapsedUs"] = (start.elapsed().as_micros() as u64).into();
        println!("{event}");
        last = Some(inputs);
    }
}
