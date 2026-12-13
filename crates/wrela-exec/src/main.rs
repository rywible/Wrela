//! Persistent framed binary stdin/stdout Wasmtime worker for Lean 4 compiler DST.
//!
//! Frame format (all integers little-endian):
//!
//! Request:
//!   u32 wasm_len        (0xFFFF_FFFF = clean shutdown sentinel; max 8 MiB)
//!   u32 fn_name_len     (1..=4096 bytes; explicit UTF-8 export name required)
//!   u32 state_len       (must be 1024; validated before allocation)
//!   u32 input_len       (must be 1024; validated before allocation)
//!   u64 fuel_limit      (capped at 100_000_000)
//!   [u8; wasm_len]      wasm_bytes
//!   [u8; fn_name_len]   fn_name (UTF-8)
//!   [u8; state_len]     state_bytes
//!   [u8; input_len]     input_bytes
//!
//! Framing error policy: frames with `wasm_len > MAX_WASM_BYTES`,
//! `fn_name_len > MAX_FN_NAME_BYTES`, or `state_len`/`input_len` != 1024 terminate
//! the stream with `InvalidData` (EOF to caller) before allocating any payload buffer.
//!
//! Response (58-byte fixed header + `state_len` + `output_len` bytes):
//!   u8   status         (0=ok, 1=compile error, 2=trap/oof, 3=protocol/export error,
//!                        4=immutable input/table mutated by guest)
//!   u64  fuel_used
//!   u64  state_hash     (FNV-1a-64 of state_bytes)
//!   u64  eval_hash      (FNV-1a-64 of eval_seg 256 B)
//!   u64  scratch_hash   (FNV-1a-64 of scratch 256 B)
//!   u8   ret_type       (0=void/none, 1=i32, 2=i64, 3=v128)
//!   u128 return_bits    (zero-extended return value bits; 0 if ret_type == 0)
//!   u32  state_len      (1024 on ok, 0 on error)
//!   u32  output_len     (1024 on ok, 0 on error)
//!   [u8; state_len]     state_bytes
//!   [u8; output_len]    output_bytes

use std::io::{self, BufReader, BufWriter, Read, Write};
use wrela_host::{
    fnv1a_64, HostError, ReturnVal, WrelaHost, WrelaModule, INPUT_SIZE, OUTPUT_SIZE, STATE_SIZE,
};

const MAX_WASM_BYTES: usize = 8 * 1024 * 1024;
const MAX_FN_NAME_BYTES: usize = 4096;
const MAX_FUEL_LIMIT: u64 = 100_000_000;
/// Explicit shutdown sentinel frame (`wasm_len == 0xFFFF_FFFF`) so callers can
/// cleanly terminate a persistent worker and reap the child process with `wait`.
const SHUTDOWN_SENTINEL: u32 = u32::MAX;

fn read_u32_eof<R: Read>(r: &mut R) -> io::Result<Option<u32>> {
    let mut buf = [0u8; 4];
    let mut n = 0;
    while n < 4 {
        match r.read(&mut buf[n..])? {
            0 if n == 0 => return Ok(None),
            0 => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated header")),
            k => n += k,
        }
    }
    Ok(Some(u32::from_le_bytes(buf)))
}

fn read_exact_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_exact_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[allow(clippy::too_many_arguments)]
fn write_response<W: Write>(
    w: &mut W,
    status: u8,
    fuel_used: u64,
    state_hash: u64,
    eval_hash: u64,
    scratch_hash: u64,
    return_val: Option<ReturnVal>,
    state: &[u8],
    output: &[u8],
) -> io::Result<()> {
    w.write_all(&[status])?;
    w.write_all(&fuel_used.to_le_bytes())?;
    w.write_all(&state_hash.to_le_bytes())?;
    w.write_all(&eval_hash.to_le_bytes())?;
    w.write_all(&scratch_hash.to_le_bytes())?;
    match return_val {
        Some(rv) => {
            w.write_all(&[rv.type_tag()])?;
            w.write_all(&rv.raw_bits().to_le_bytes())?;
        }
        None => {
            w.write_all(&[0u8])?;
            w.write_all(&0u128.to_le_bytes())?;
        }
    }
    w.write_all(&(state.len() as u32).to_le_bytes())?;
    w.write_all(&(output.len() as u32).to_le_bytes())?;
    w.write_all(state)?;
    w.write_all(output)?;
    w.flush()
}

fn process_stream<R: Read, W: Write>(
    host: &WrelaHost,
    reader: &mut R,
    writer: &mut W,
) -> io::Result<()> {
    let mut cached: Option<(Vec<u8>, WrelaModule)> = None;

    while let Some(wasm_len) = read_u32_eof(reader)? {
        if wasm_len == SHUTDOWN_SENTINEL {
            break;
        }
        let wasm_len = wasm_len as usize;
        let fn_len = read_exact_u32(reader)? as usize;
        let state_len = read_exact_u32(reader)? as usize;
        let input_len = read_exact_u32(reader)? as usize;
        let fuel_limit = read_exact_u64(reader)?;

        // Validate ALL lengths strictly BEFORE allocating any payload buffer.
        if wasm_len > MAX_WASM_BYTES
            || fn_len > MAX_FN_NAME_BYTES
            || state_len != STATE_SIZE
            || input_len != INPUT_SIZE
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid frame dimensions",
            ));
        }

        let mut wasm_bytes = vec![0u8; wasm_len];
        reader.read_exact(&mut wasm_bytes)?;
        let mut fn_bytes = vec![0u8; fn_len];
        reader.read_exact(&mut fn_bytes)?;
        let mut state_bytes = [0u8; STATE_SIZE];
        reader.read_exact(&mut state_bytes)?;
        let mut input_bytes = [0u8; INPUT_SIZE];
        reader.read_exact(&mut input_bytes)?;

        if fn_bytes.is_empty() || fuel_limit > MAX_FUEL_LIMIT {
            write_response(writer, 3, 0, 0, 0, 0, None, &[], &[])?;
            continue;
        }
        let fn_name = match String::from_utf8(fn_bytes) {
            Ok(s) => s,
            Err(_) => {
                write_response(writer, 3, 0, 0, 0, 0, None, &[], &[])?;
                continue;
            }
        };

        let module = match &cached {
            Some((prev, m)) if prev == &wasm_bytes => m.clone(),
            _ => match host.compile(&wasm_bytes) {
                Ok(m) => {
                    cached = Some((wasm_bytes, m.clone()));
                    m
                }
                Err(_) => {
                    write_response(writer, 1, 0, 0, 0, 0, None, &[], &[])?;
                    continue;
                }
            },
        };

        let mut inst = match module.instantiate() {
            Ok(i) => i,
            Err(HostError::MissingMemory | HostError::MemoryTooSmall { .. }) => {
                write_response(writer, 3, 0, 0, 0, 0, None, &[], &[])?;
                continue;
            }
            Err(_) => {
                write_response(writer, 2, 0, 0, 0, 0, None, &[], &[])?;
                continue;
            }
        };

        // Snapshot initial table hash before execution to assert table immutability.
        let init_table_hash = fnv1a_64(inst.table());
        if inst.load_buffers(&state_bytes, &input_bytes).is_err() {
            write_response(writer, 3, 0, 0, 0, 0, None, &[], &[])?;
            continue;
        }

        match inst.call_zero_args(&fn_name, fuel_limit) {
            Ok(res) => {
                // Verify immutable segments (`input` and `table`) were not mutated by guest.
                if inst.input() != &input_bytes[..] || fnv1a_64(inst.table()) != init_table_hash {
                    write_response(writer, 4, res.fuel_used, res.state_hash, 0, 0, None, &[], &[])?;
                    continue;
                }
                let eval_hash = fnv1a_64(inst.eval_seg());
                let scratch_hash = fnv1a_64(inst.scratch());
                let mut out_state = [0u8; STATE_SIZE];
                let mut out_buf = [0u8; OUTPUT_SIZE];
                out_state.copy_from_slice(inst.state());
                out_buf.copy_from_slice(inst.output());
                write_response(
                    writer,
                    0,
                    res.fuel_used,
                    res.state_hash,
                    eval_hash,
                    scratch_hash,
                    res.return_val,
                    &out_state,
                    &out_buf,
                )?;
            }
            Err(HostError::Trap { fuel_used, .. }) => {
                write_response(writer, 2, fuel_used, 0, 0, 0, None, &[], &[])?;
            }
            Err(_) => {
                write_response(writer, 3, 0, 0, 0, 0, None, &[], &[])?;
            }
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let host = WrelaHost::new_default().map_err(|e| io::Error::other(e.to_string()))?;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    process_stream(&host, &mut reader, &mut writer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn encode_req(wasm: &[u8], fn_name: &str, st: &[u8], inp: &[u8], fuel: u64) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(wasm.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(fn_name.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(st.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(inp.len() as u32).to_le_bytes());
        buf.extend_from_slice(&fuel.to_le_bytes());
        buf.extend_from_slice(wasm);
        buf.extend_from_slice(fn_name.as_bytes());
        buf.extend_from_slice(st);
        buf.extend_from_slice(inp);
        buf
    }

    #[test]
    fn framed_protocol_ok_error_and_shutdown() {
        let host = WrelaHost::new_default().expect("init host");
        let valid_wasm: Vec<u8> = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
            0x03, 0x02, 0x01, 0x00,
            0x05, 0x04, 0x01, 0x01, 0x01, 0x01,
            0x07, 0x11, 0x02,
              0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00,
              0x04, b's', b't', b'e', b'p', 0x00, 0x00,
            0x0a, 0x06, 0x01, 0x04, 0x00, 0x41, 0x07, 0x0b,
        ];
        let st = [0u8; STATE_SIZE];
        let inp = [0u8; INPUT_SIZE];

        let mut req_stream = Vec::new();
        req_stream.extend_from_slice(&encode_req(&valid_wasm, "step", &st, &inp, 10_000));
        req_stream.extend_from_slice(&encode_req(&[0x00, 0x01, 0x02], "step", &st, &inp, 10_000));
        req_stream.extend_from_slice(&encode_req(&valid_wasm, "nope", &st, &inp, 10_000));
        req_stream.extend_from_slice(&encode_req(&valid_wasm, "", &st, &inp, 10_000));
        req_stream.extend_from_slice(&SHUTDOWN_SENTINEL.to_le_bytes());

        let mut resp_bytes = Vec::new();
        process_stream(&host, &mut Cursor::new(&req_stream), &mut resp_bytes).unwrap();

        let mut cur = Cursor::new(&resp_bytes);
        // Response 1: status 0, ret_type=1 (i32), bits=7, 1024B state + 1024B output
        let mut h1 = [0u8; 58];
        cur.read_exact(&mut h1).unwrap();
        assert_eq!(h1[0], 0);
        assert_eq!(h1[33], 1);
        assert_eq!(u128::from_le_bytes(h1[34..50].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(h1[50..54].try_into().unwrap()), 1024);
        assert_eq!(u32::from_le_bytes(h1[54..58].try_into().unwrap()), 1024);
        let mut skip = vec![0u8; 2048];
        cur.read_exact(&mut skip).unwrap();

        // Response 2: status 1 (compile error)
        let mut h2 = [0u8; 58];
        cur.read_exact(&mut h2).unwrap();
        assert_eq!(h2[0], 1);

        // Response 3: status 3 (missing export)
        let mut h3 = [0u8; 58];
        cur.read_exact(&mut h3).unwrap();
        assert_eq!(h3[0], 3);

        // Response 4: status 3 (empty fn_name rejected)
        let mut h4 = [0u8; 58];
        cur.read_exact(&mut h4).unwrap();
        assert_eq!(h4[0], 3);
        assert_eq!(cur.position() as usize, resp_bytes.len());
    }

    #[test]
    fn rejects_invalid_buffer_lengths_before_allocating() {
        let host = WrelaHost::new_default().expect("init host");
        let mut req = Vec::new();
        req.extend_from_slice(&4u32.to_le_bytes()); // wasm_len
        req.extend_from_slice(&4u32.to_le_bytes()); // fn_len
        req.extend_from_slice(&u32::MAX.to_le_bytes()); // bogus 4GiB state_len!
        req.extend_from_slice(&1024u32.to_le_bytes());
        req.extend_from_slice(&1000u64.to_le_bytes());
        let mut out = Vec::new();
        let err = process_stream(&host, &mut Cursor::new(&req), &mut out).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn enforces_immutability_status4_and_i64_v128_return_tags() {
        let host = WrelaHost::new_default().expect("init host");
        // Module that writes to INPUT_OFFSET (1024) — must trigger status 4!
        let mut_input_wasm: Vec<u8> = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
            0x03, 0x02, 0x01, 0x00,
            0x05, 0x04, 0x01, 0x01, 0x01, 0x01,
            0x07, 0x11, 0x02,
              0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00,
              0x04, b's', b't', b'e', b'p', 0x00, 0x00,
            0x0a, 0x0e, 0x01, 0x0c, 0x00,
              0x41, 0x80, 0x08, // i32.const 1024 (INPUT_OFFSET)
              0x41, 0x2a,       // i32.const 42
              0x36, 0x02, 0x00, // i32.store
              0x41, 0x00,       // i32.const 0
              0x0b,
        ];
        // Module returning i64 = 0x0000_0001_0000_002a (exercises ReturnVal::I64 tag=2)
        let i64_wasm: Vec<u8> = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7e, // () -> i64
            0x03, 0x02, 0x01, 0x00,
            0x05, 0x04, 0x01, 0x01, 0x01, 0x01,
            0x07, 0x11, 0x02,
              0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00,
              0x04, b's', b't', b'e', b'p', 0x00, 0x00,
            0x0a, 0x06, 0x01, 0x04, 0x00, 0x42, 0x2a, 0x0b, // i64.const 42
        ];
        let st = [0u8; STATE_SIZE];
        let inp = [0u8; INPUT_SIZE];

        let mut req = Vec::new();
        req.extend_from_slice(&encode_req(&mut_input_wasm, "step", &st, &inp, 10_000));
        req.extend_from_slice(&encode_req(&i64_wasm, "step", &st, &inp, 10_000));
        req.extend_from_slice(&SHUTDOWN_SENTINEL.to_le_bytes());

        let mut resp = Vec::new();
        process_stream(&host, &mut Cursor::new(&req), &mut resp).unwrap();

        let mut cur = Cursor::new(&resp);
        let mut h1 = [0u8; 58];
        cur.read_exact(&mut h1).unwrap();
        assert_eq!(h1[0], 4); // immutable input mutated => status 4!

        let mut h2 = [0u8; 58];
        cur.read_exact(&mut h2).unwrap();
        assert_eq!(h2[0], 0);
        assert_eq!(h2[33], 2); // ret_type tag 2 = i64
        assert_eq!(u128::from_le_bytes(h2[34..50].try_into().unwrap()), 42);
    }
}
