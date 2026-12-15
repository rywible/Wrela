//! Exercise the binary that the compiler DST talks to, including stream recovery.
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use wrela_host::{fnv1a_64, INPUT_SIZE, OUTPUT_SIZE, STATE_SIZE};

// (module (memory (export "memory") 1 1)
//   (func (export "step") (result i32) (i32.load8_u (i32.const 0))))
const READ_STATE: &[u8] = b"\0asm\x01\0\0\0\
    \x01\x05\x01\x60\0\x01\x7f\x03\x02\x01\0\x05\x04\x01\x01\x01\x01\
    \x07\x11\x02\x06memory\x02\0\x04step\0\0\
    \x0a\x09\x01\x07\0\x41\0\x2d\0\0\x0b";

#[test]
fn persistent_worker_reloads_state_across_failed_and_cached_requests() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_wrela-exec"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut tx = child.stdin.take().unwrap();
    let mut rx = child.stdout.take().unwrap();
    for (wasm, first) in [(READ_STATE, 77u8), (&b"bad"[..], 12), (READ_STATE, 231)] {
        let mut state = [0u8; STATE_SIZE];
        state[0] = first;
        state[STATE_SIZE - 1] = !first;
        for n in [wasm.len(), 4, STATE_SIZE, INPUT_SIZE] {
            tx.write_all(&(n as u32).to_le_bytes()).unwrap();
        }
        tx.write_all(&10000u64.to_le_bytes()).unwrap();
        tx.write_all(wasm).unwrap();
        tx.write_all(b"step").unwrap();
        tx.write_all(&state).unwrap();
        tx.write_all(&[0xaa; INPUT_SIZE]).unwrap();
        tx.flush().unwrap();

        let mut header = [0u8; 58];
        rx.read_exact(&mut header).unwrap();
        if wasm != READ_STATE {
            assert_eq!(header[0], 1);
            assert_eq!(&header[50..], &[0; 8]);
            continue;
        }
        assert_eq!(header[0], 0);
        assert_eq!(&header[9..17], &fnv1a_64(&state).to_le_bytes());
        assert_eq!(header[33], 1);
        assert_eq!(&header[34..50], &u128::from(first).to_le_bytes());
        assert_eq!(&header[50..54], &(STATE_SIZE as u32).to_le_bytes());
        assert_eq!(&header[54..], &(OUTPUT_SIZE as u32).to_le_bytes());
        let mut reply = [0u8; STATE_SIZE + OUTPUT_SIZE];
        rx.read_exact(&mut reply).unwrap();
        assert_eq!(&reply[..STATE_SIZE], &state);
        assert_eq!(&reply[STATE_SIZE..], &[0; OUTPUT_SIZE]);
    }
    tx.write_all(&u32::MAX.to_le_bytes()).unwrap();
    assert_eq!(rx.read(&mut [0u8]).unwrap(), 0);
    assert!(child.wait().unwrap().success());
}
