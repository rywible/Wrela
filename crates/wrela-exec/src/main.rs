//! Persistent framed binary stdin/stdout Wasmtime worker for Lean 4 compiler DST.
//!
//! Frame format (all integers little-endian):
//!
//! Request:
//!   u32 wasm_len
//!   u32 fn_name_len (0 => "step")
//!   u32 state_len   (must be 1024)
//!   u32 input_len   (must be 1024)
//!   u64 fuel_limit
//!   [u8; wasm_len]    wasm_bytes
//!   [u8; fn_name_len] fn_name (UTF-8)
//!   [u8; state_len]   state_bytes
//!   [u8; input_len]   input_bytes
//!
//! Response:
//!   u8   status      (0 = ok, 1 = compile error, 2 = trap/oom/oof, 3 = protocol/export error)
//!   u64  fuel_used
//!   u64  state_hash  (FNV-1a-64 of state_bytes)
//!   u8   has_return  (1 if function returned a value, 0 otherwise)
//!   u128 return_bits (zero-extended return value bits; 0 if has_return == 0)
//!   u32  state_len   (1024 on ok, 0 on error)
//!   u32  output_len  (1024 on ok, 0 on error)
//!   [u8; state_len]  state_bytes
//!   [u8; output_len] output_bytes

use std::io::{self, BufReader, BufWriter, Read, Write};
use wrela_host::{HostError, WrelaHost, WrelaModule, INPUT_SIZE, OUTPUT_SIZE, STATE_SIZE};

const MAX_WASM_BYTES: usize = 8 * 1024 * 1024;
const MAX_FN_NAME_BYTES: usize = 4096;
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

fn write_response<W: Write>(
    w: &mut W,
    status: u8,
    fuel_used: u64,
    state_hash: u64,
    return_bits: Option<u128>,
    state: &[u8],
    output: &[u8],
) -> io::Result<()> {
    w.write_all(&[status])?;
    w.write_all(&fuel_used.to_le_bytes())?;
    w.write_all(&state_hash.to_le_bytes())?;
    match return_bits {
        Some(bits) => {
            w.write_all(&[1u8])?;
            w.write_all(&bits.to_le_bytes())?;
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

        if wasm_len > MAX_WASM_BYTES || fn_len > MAX_FN_NAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "frame size exceeds limit",
            ));
        }

        let mut wasm_bytes = vec![0u8; wasm_len];
        reader.read_exact(&mut wasm_bytes)?;
        let mut fn_bytes = vec![0u8; fn_len];
        reader.read_exact(&mut fn_bytes)?;
        let mut state_bytes = vec![0u8; state_len];
        reader.read_exact(&mut state_bytes)?;
        let mut input_bytes = vec![0u8; input_len];
        reader.read_exact(&mut input_bytes)?;

        if state_len != STATE_SIZE || input_len != INPUT_SIZE {
            write_response(writer, 3, 0, 0, None, &[], &[])?;
            continue;
        }
        let fn_name = if fn_bytes.is_empty() {
            "step".to_string()
        } else {
            match String::from_utf8(fn_bytes) {
                Ok(s) => s,
                Err(_) => {
                    write_response(writer, 3, 0, 0, None, &[], &[])?;
                    continue;
                }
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
                    write_response(writer, 1, 0, 0, None, &[], &[])?;
                    continue;
                }
            },
        };

        let mut inst = match module.instantiate() {
            Ok(i) => i,
            Err(HostError::MissingMemory | HostError::MemoryTooSmall { .. }) => {
                write_response(writer, 3, 0, 0, None, &[], &[])?;
                continue;
            }
            Err(_) => {
                write_response(writer, 2, 0, 0, None, &[], &[])?;
                continue;
            }
        };

        if inst.load_buffers(&state_bytes, &input_bytes).is_err() {
            write_response(writer, 3, 0, 0, None, &[], &[])?;
            continue;
        }

        match inst.call_zero_args(&fn_name, fuel_limit) {
            Ok(res) => {
                let mut out_state = [0u8; STATE_SIZE];
                let mut out_buf = [0u8; OUTPUT_SIZE];
                out_state.copy_from_slice(inst.state());
                out_buf.copy_from_slice(inst.output());
                write_response(
                    writer,
                    0,
                    res.fuel_used,
                    res.state_hash,
                    res.return_bits,
                    &out_state,
                    &out_buf,
                )?;
            }
            Err(HostError::Trap { fuel_used, .. }) => {
                write_response(writer, 2, fuel_used, 0, None, &[], &[])?;
            }
            Err(_) => {
                write_response(writer, 3, 0, 0, None, &[], &[])?;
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
        // Valid minimal module: step() -> i32 returning 7 and leaving state/output intact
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
        // Frame 1: valid execution
        req_stream.extend_from_slice(&encode_req(&valid_wasm, "step", &st, &inp, 10_000));
        // Frame 2: invalid wasm (compile error => status 1)
        req_stream.extend_from_slice(&encode_req(&[0x00, 0x01, 0x02], "step", &st, &inp, 10_000));
        // Frame 3: missing export (status 3)
        req_stream.extend_from_slice(&encode_req(&valid_wasm, "nope", &st, &inp, 10_000));
        // Frame 4: explicit shutdown sentinel
        req_stream.extend_from_slice(&SHUTDOWN_SENTINEL.to_le_bytes());

        let mut resp_bytes = Vec::new();
        process_stream(&host, &mut Cursor::new(&req_stream), &mut resp_bytes).unwrap();

        let mut cur = Cursor::new(&resp_bytes);
        // Response 1: status 0, return 7, 1024B state + 1024B output
        let mut h1 = [0u8; 42];
        cur.read_exact(&mut h1).unwrap();
        assert_eq!(h1[0], 0);
        assert_eq!(h1[17], 1);
        assert_eq!(u128::from_le_bytes(h1[18..34].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(h1[34..38].try_into().unwrap()), 1024);
        assert_eq!(u32::from_le_bytes(h1[38..42].try_into().unwrap()), 1024);
        let mut skip = vec![0u8; 2048];
        cur.read_exact(&mut skip).unwrap();

        // Response 2: status 1 (compile error)
        let mut h2 = [0u8; 42];
        cur.read_exact(&mut h2).unwrap();
        assert_eq!(h2[0], 1);
        assert_eq!(u32::from_le_bytes(h2[34..38].try_into().unwrap()), 0);

        // Response 3: status 3 (missing export)
        let mut h3 = [0u8; 42];
        cur.read_exact(&mut h3).unwrap();
        assert_eq!(h3[0], 3);
        assert_eq!(cur.position() as usize, resp_bytes.len());
    }
}
