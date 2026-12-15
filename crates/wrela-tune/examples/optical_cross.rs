//! Offline fit only. The .Wrela cartridge is the sole sample generator.
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};
use wrela_tune::optical_miner::{CompiledOracle, Cross, BINS, CORE_BYTES, RANK};
use wrela_tune::OracleClient;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let argv: Vec<_> = std::env::args_os().skip(1).collect();
    if !(2..=3).contains(&argv.len()) {
        return Err("expected CARTRIDGE OUTPUT_DIR [CYCLES]".into());
    }
    let input = PathBuf::from(&argv[0]);
    let dir = PathBuf::from(&argv[1]);
    let cycles = argv
        .get(2)
        .map(|v| v.to_string_lossy().parse::<usize>())
        .transpose()?
        .unwrap_or(2);
    let mut worker = OracleClient::discover(None)?.spawn_worker()?;
    let mut oracle = CompiledOracle::load(&mut worker, &input)?;
    let started = Instant::now();
    let seed = 0x3510_7c8d;
    let fit = Cross::new(&mut oracle)
        .centered(seed, 1024)?
        .fit(cycles, seed)?;
    let us = started.elapsed().as_micros() as u64;
    let mut packet = b"WTT2".to_vec();
    packet.extend(fit.shifts.map(|x| x as u8));
    packet.extend([RANK as u8, BINS as u8]);
    for pair in oracle.source_sha256.as_bytes().chunks_exact(2) {
        packet.push(u8::from_str_radix(std::str::from_utf8(pair)?, 16)?);
    }
    packet.extend(fit.cores.iter().map(|x| *x as u8));
    packet.extend(fit.center.iter().flat_map(|x| x.to_le_bytes()));
    assert_eq!(packet.len(), 76 + CORE_BYTES);
    let keys: Vec<u8> = fit.training.keys().flatten().copied().collect();
    // A response outside the chart (including an exhausted ray) is an
    // experimental failure, never a license to certify the approximation.
    let incomplete = fit.training.values().filter(|v| v[7] != 0).count();
    let report = json!({
        "input":input,"sourceSha256":oracle.source_sha256,"moduleSha256":oracle.module_sha256,
        "packetSha256":format!("{:x}",Sha256::digest(&packet)),
        "trainingKeysSha256":format!("{:x}",Sha256::digest(&keys)),
        "center":fit.center,"seed":seed,"calls":oracle.calls,"incomplete":incomplete,"fuel":oracle.fuel,"sweeps":fit.sweeps,
        "shifts":fit.shifts,"fitUs":us,"coreBytes":CORE_BYTES,"packetBytes":packet.len(),
        "certificateBytes":0,"certifiedCells":0,"exactFallbackRequired":true,
        "trainingKeyBytes":keys.len()
    });
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("fit.wtt"), packet)?;
    std::fs::write(dir.join("training.keys"), keys)?;
    std::fs::write(dir.join("fit.json"), serde_json::to_vec_pretty(&report)?)?;
    println!("{report}");
    if incomplete != 0 {
        return Err("reference sampler did not finish".into());
    }
    Ok(())
}
