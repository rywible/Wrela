//! Feed the single-file commands the same closed source as the normal client.
//! Lean discovers the imports, checks the graph and renders the linked world.
//! A closed input stays byte-identical, including its diagnostic spans.
use std::path::{Path, PathBuf};
use wrela_tune::{OracleClient, OracleWorker};

pub fn linker() -> OracleWorker {
    OracleClient::discover(Some(&super::oracle_bin()))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

#[allow(dead_code)]
pub fn closed(worker: &mut OracleWorker, directory: &Path, source: &Path) -> PathBuf {
    closed_world(worker, directory, source).unwrap_or_else(|| {
        panic!(
            "expected standalone world, got module-only cartridge {}",
            source.display()
        )
    })
}

/// Link a cartridge and return the closed world path, or `None` if `wrela-oracle`
/// confirms it is a valid `module`-only library (e.g. `BranchBank`, `AgentMindV2`).
#[allow(dead_code)]
pub fn closed_world(
    worker: &mut OracleWorker,
    directory: &Path,
    source: &Path,
) -> Option<PathBuf> {
    let raw = std::fs::read(source).unwrap();
    let reply = worker.link_file(source, &raw).unwrap();
    assert!(
        reply.accepted,
        "link {} failed: {}",
        source.display(),
        reply.metadata,
    );
    if reply.metadata.get("modules").is_some() {
        return None;
    }
    assert!(
        reply.metadata["closed"] == true && !reply.artifact.is_empty(),
        "link {} did not close a world: {}",
        source.display(),
        reply.metadata,
    );
    if reply.artifact == raw {
        return Some(source.to_owned());
    }
    let path = directory.join(source.file_name().unwrap());
    std::fs::write(&path, reply.artifact).unwrap();
    Some(path)
}
