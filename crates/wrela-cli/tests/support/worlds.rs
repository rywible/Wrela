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

pub fn closed(worker: &mut OracleWorker, directory: &Path, source: &Path) -> PathBuf {
    let raw = std::fs::read(source).unwrap();
    let reply = worker.link_file(source, &raw).unwrap();
    assert!(
        reply.accepted && reply.metadata["closed"] == true && !reply.artifact.is_empty(),
        "link {} failed: {}",
        source.display(),
        reply.metadata,
    );
    if reply.artifact == raw {
        return source.to_owned();
    }
    let path = directory.join(source.file_name().unwrap());
    std::fs::write(&path, reply.artifact).unwrap();
    path
}
