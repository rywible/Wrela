//! Standalone `wrela-web` CLI binary supporting `--dialogue [--bind ADDR]`
//! for live two-way Human <-> Resident Talk/Point sessions over HTTP/JSON + SSE.

use std::env;
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use wrela_web::dialogue_server::{DialogueSessionServer, StandaloneDialogueBackend};

fn print_usage() {
    eprintln!(
        "Usage:\n  wrela-web --dialogue [--bind 127.0.0.1:8787]\n\nOptions:\n  --dialogue        Start the live HTTP/JSON + SSE human<->resident dialogue session server\n  --bind <addr>     Address to bind (default: 127.0.0.1:8787)\n  -h, --help        Show this help message"
    );
}

fn main() {
    let mut args = env::args().skip(1);
    let mut dialogue_mode = false;
    let mut bind_addr = "127.0.0.1:8787".to_string();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dialogue" => dialogue_mode = true,
            "--bind" => {
                let Some(addr) = args.next() else {
                    eprintln!("error: --bind requires an address argument");
                    process::exit(2);
                };
                bind_addr = addr;
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("error: unrecognized argument '{other}'");
                print_usage();
                process::exit(2);
            }
        }
    }

    if !dialogue_mode {
        print_usage();
        process::exit(2);
    }

    let server = match DialogueSessionServer::start(
        &bind_addr,
        Box::new(StandaloneDialogueBackend::default_fold_valley_room()),
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to start dialogue server on {bind_addr}: {e}");
            process::exit(1);
        }
    };

    println!(
        "{}",
        serde_json::json!({
            "service": "wrela-dialogue-server",
            "url": server.base_url(),
            "endpoints": [
                "GET /api/health",
                "GET /api/state",
                "GET /api/events?since=0",
                "POST /api/move",
                "POST /api/look",
                "POST /api/point",
                "POST /api/talk",
                "POST /api/sleep"
            ]
        })
    );

    let keep_running = Arc::new(AtomicBool::new(true));
    while keep_running.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
    }
    server.shutdown();
}
