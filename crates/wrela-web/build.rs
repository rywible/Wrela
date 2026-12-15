// The same allowlist guards Cargo, the development server and check-v2.
use std::process::Command;

fn main() {
    for path in ["web", "archive.js", "../../scripts", "../../cartridges"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let status = Command::new("python3")
        .args(["-B", "../../scripts/check_native_visuals.py"])
        .status()
        .expect("Python 3 is required to check the Wrela browser boundary");
    assert!(status.success(), "native Wrela visual boundary failed");
}
