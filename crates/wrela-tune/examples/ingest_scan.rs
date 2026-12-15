use std::{fs, path::PathBuf};
use wrela_tune::{photogrammetry_ingest::Reducer, OracleClient};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    let [key, dir, size, out] = argv.as_slice() else {
        return Err("expected KEY CACHE_DIR SIDE OUTPUT.Wrela".into());
    };
    let output = PathBuf::from(out);
    let kernel =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/bench_v2/scan_mip.Wrela");
    let mut worker = OracleClient::discover(None)?.spawn_worker()?;
    let mut reducer = Reducer::load(&mut worker, &kernel)?;
    let (module, receipt) = reducer.import(key, dir.as_ref(), size.parse()?)?;
    fs::write(&output, module)?;
    fs::write(
        output.with_extension("json"),
        serde_json::to_string_pretty(&receipt)? + "\n",
    )?;
    println!("{receipt}");
    Ok(())
}
