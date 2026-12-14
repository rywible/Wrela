//! Phase 32 Zero-Subprocess In-Process Lean 4 Compiler Driver (`libwrela_oracle_ffi`).
//!
//! Dynamically loads `libwrela_oracle_ffi.dylib` (macOS) / `libwrela_oracle_ffi.so`
//! (Linux) built from `spec/WrelaFfi.lean` + `spec/ffi/wrela_ffi_shim.c` via POSIX
//! `dlopen`/`dlsym` (zero extra Cargo dependencies, offline-clean).
//!
//! Architecture boundary (unchanged):
//! - Rust remains 100% syntax-blind and semantics-blind on `.Wrela` source.
//! - Raw source bytes are passed directly into the exact verified Lean 4 compiler
//!   in-process (zero subprocess fork/exec, zero temp files, zero hex/JSON-escape
//!   overhead for `.wasm` and `.wgsl`), producing bit-identical output to
//!   `wrela-oracle` at `< 1 ms` typical world latency.

use crate::invariant_solver::{CheckLawCertReport, LowerAdjointReport, ProveLawsReport};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const RTLD_NOW: c_int = 0x2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: c_int = 0x0;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[repr(C)]
struct WrelaFfiRawResult {
    meta_json: *mut c_char,
    meta_len: usize,
    wasm_bytes: *mut u8,
    wasm_len: usize,
    wgsl_text: *mut c_char,
    wgsl_len: usize,
}

impl Default for WrelaFfiRawResult {
    fn default() -> Self {
        Self {
            meta_json: std::ptr::null_mut(),
            meta_len: 0,
            wasm_bytes: std::ptr::null_mut(),
            wasm_len: 0,
            wgsl_text: std::ptr::null_mut(),
            wgsl_len: 0,
        }
    }
}

type InitFn = unsafe extern "C" fn() -> c_int;
type FreeStrFn = unsafe extern "C" fn(*mut c_char);
type FreeRawFn = unsafe extern "C" fn(*mut WrelaFfiRawResult);
type CompileRawFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const c_char,
    usize,
    u8,
    *const c_char,
    usize,
    *const c_char,
    usize,
    *const c_char,
    usize,
    *const c_char,
    usize,
    u8,
    *mut WrelaFfiRawResult,
) -> c_int;
type ProveLawsFn = unsafe extern "C" fn(*const u8, usize) -> *mut c_char;
type CheckLawCertFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const c_char,
    usize,
    *const c_char,
    usize,
) -> *mut c_char;
type LowerAdjointRawFn =
    unsafe extern "C" fn(*const u8, usize, *const c_char, usize, *mut WrelaFfiRawResult) -> c_int;
type EvalDeclFn =
    unsafe extern "C" fn(*const u8, usize, *const u8, usize, *const u8, usize, u32) -> *mut c_char;
type CompileEndToEndRawFn =
    unsafe extern "C" fn(*const u8, usize, u8, u8, u8, *mut WrelaFfiRawResult) -> c_int;

/// Output of an in-process zero-copy Lean compilation call.
#[derive(Clone, Debug)]
pub struct InProcessCompileOutput {
    pub meta: serde_json::Value,
    pub wasm_bytes: Vec<u8>,
    pub wgsl_source: String,
}

/// Output of an in-process zero-copy Phase 31 reversible AD lowering call.
#[derive(Clone, Debug)]
pub struct InProcessAdjointOutput {
    pub report: LowerAdjointReport,
    pub wasm_bytes: Vec<u8>,
    pub wgsl_source: String,
}

/// Thread-safe handle to the in-process Lean 4 Wrela compiler shared library.
pub struct InProcessCompiler {
    lib_path: PathBuf,
    _handle: *mut c_void,
    free_str: FreeStrFn,
    free_raw: FreeRawFn,
    compile_raw: CompileRawFn,
    prove_laws: ProveLawsFn,
    check_law_cert: CheckLawCertFn,
    lower_adjoint_raw: LowerAdjointRawFn,
    eval_decl: EvalDeclFn,
    compile_e2e_raw: CompileEndToEndRawFn,
}

// Safety: `wrela_ffi_shim.c` initializes Lean once via `pthread_once` and serializes
// every FFI call with `pthread_mutex_t`, and the `dlopen` handle lives for `'static`.
unsafe impl Send for InProcessCompiler {}
unsafe impl Sync for InProcessCompiler {}

struct RawGuard<'a> {
    free_fn: FreeRawFn,
    raw: WrelaFfiRawResult,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> Drop for RawGuard<'a> {
    fn drop(&mut self) {
        unsafe {
            (self.free_fn)(&mut self.raw);
        }
    }
}

struct StrGuard<'a> {
    free_fn: FreeStrFn,
    ptr: *mut c_char,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> Drop for StrGuard<'a> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                (self.free_fn)(self.ptr);
            }
        }
    }
}

fn lib_filename() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "libwrela_oracle_ffi.dylib"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "libwrela_oracle_ffi.so"
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name {name:?}"))?;
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        let err = dlerror();
        let msg = if err.is_null() {
            "symbol not found".to_string()
        } else {
            CStr::from_ptr(err).to_string_lossy().into_owned()
        };
        return Err(format!("dlsym({name}) failed: {msg}"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

fn candidate_lib_paths(explicit: Option<&Path>) -> Vec<PathBuf> {
    if let Some(p) = explicit {
        return vec![p.to_path_buf()];
    }
    let fname = lib_filename();
    let mut out = Vec::new();
    if let Ok(env_p) = std::env::var("WRELA_ORACLE_FFI_LIB") {
        if !env_p.is_empty() {
            out.push(PathBuf::from(env_p));
        }
    }
    out.push(PathBuf::from("spec/.lake/build/lib").join(fname));
    out.push(PathBuf::from("../spec/.lake/build/lib").join(fname));
    out.push(PathBuf::from("../../spec/.lake/build/lib").join(fname));
    out.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../spec/.lake/build/lib")
            .join(fname),
    );
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join(fname));
        }
    }
    out
}

static DEFAULT_COMPILER: OnceLock<Result<InProcessCompiler, String>> = OnceLock::new();

impl InProcessCompiler {
    /// Load a specific `libwrela_oracle_ffi.{dylib,so}` path directly.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!(
                "in-process Lean FFI library not found at {} (run `bash spec/build-ffi.sh`)",
                path.display()
            ));
        }
        let cpath = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| format!("NUL byte in library path {}", path.display()))?;
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                "unknown dlopen error".to_string()
            } else {
                unsafe { CStr::from_ptr(err).to_string_lossy().into_owned() }
            };
            return Err(format!("dlopen({}) failed: {msg}", path.display()));
        }
        let init_fn: InitFn = unsafe { load_sym(handle, "wrela_ffi_init")? };
        let free_str: FreeStrFn = unsafe { load_sym(handle, "wrela_ffi_free_str")? };
        let free_raw: FreeRawFn = unsafe { load_sym(handle, "wrela_ffi_free_raw_result")? };
        let compile_raw: CompileRawFn = unsafe { load_sym(handle, "wrela_c_compile_raw")? };
        let prove_laws: ProveLawsFn = unsafe { load_sym(handle, "wrela_c_prove_laws_json")? };
        let check_law_cert: CheckLawCertFn =
            unsafe { load_sym(handle, "wrela_c_check_law_cert_json")? };
        let lower_adjoint_raw: LowerAdjointRawFn =
            unsafe { load_sym(handle, "wrela_c_lower_adjoint_raw")? };
        let eval_decl: EvalDeclFn = unsafe { load_sym(handle, "wrela_c_eval_decl_json")? };
        let compile_e2e_raw: CompileEndToEndRawFn =
            unsafe { load_sym(handle, "wrela_c_compile_end_to_end_raw")? };

        let ok = unsafe { init_fn() };
        if ok != 1 {
            return Err(format!(
                "wrela_ffi_init() failed for {}",
                path.display()
            ));
        }
        Ok(Self {
            lib_path: path.to_path_buf(),
            _handle: handle,
            free_str,
            free_raw,
            compile_raw,
            prove_laws,
            check_law_cert,
            lower_adjoint_raw,
            eval_decl,
            compile_e2e_raw,
        })
    }

    /// Discover and initialize the singleton in-process Lean compiler once per process.
    /// Returns `Err` if `WRELA_FORCE_SUBPROCESS=1` is set or the shared library is absent.
    pub fn global() -> Result<&'static Self, String> {
        if std::env::var("WRELA_FORCE_SUBPROCESS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        {
            return Err("WRELA_FORCE_SUBPROCESS=1 requested subprocess wrela-oracle".to_string());
        }
        let res = DEFAULT_COMPILER.get_or_init(|| {
            for cand in candidate_lib_paths(None) {
                if cand.is_file() {
                    return Self::load_from_path(&cand);
                }
            }
            Err(format!(
                "could not locate {} (run `bash spec/build-ffi.sh`)",
                lib_filename()
            ))
        });
        res.as_ref().map_err(|e| e.clone())
    }

    pub fn lib_path(&self) -> &Path {
        &self.lib_path
    }

    fn unpack_raw(&self, guard: &RawGuard<'_>) -> Result<InProcessCompileOutput, String> {
        if guard.raw.meta_json.is_null() {
            return Err("in-process Lean compiler returned null metadata".to_string());
        }
        let meta_slice = unsafe {
            std::slice::from_raw_parts(guard.raw.meta_json as *const u8, guard.raw.meta_len)
        };
        let meta: serde_json::Value = serde_json::from_slice(meta_slice)
            .map_err(|e| format!("in-process compiler JSON parse error: {e}"))?;
        let wasm_bytes = if !guard.raw.wasm_bytes.is_null() && guard.raw.wasm_len > 0 {
            unsafe { std::slice::from_raw_parts(guard.raw.wasm_bytes, guard.raw.wasm_len) }.to_vec()
        } else {
            Vec::new()
        };
        let wgsl_source = if !guard.raw.wgsl_text.is_null() && guard.raw.wgsl_len > 0 {
            let s = unsafe {
                std::slice::from_raw_parts(guard.raw.wgsl_text as *const u8, guard.raw.wgsl_len)
            };
            String::from_utf8(s.to_vec())
                .map_err(|e| format!("in-process WGSL UTF-8 error: {e}"))?
        } else {
            String::new()
        };
        Ok(InProcessCompileOutput {
            meta,
            wasm_bytes,
            wgsl_source,
        })
    }

    fn unpack_json_str(&self, ptr: *mut c_char) -> Result<String, String> {
        let guard = StrGuard {
            free_fn: self.free_str,
            ptr,
            _marker: std::marker::PhantomData,
        };
        if guard.ptr.is_null() {
            return Err("in-process Lean compiler returned null string".to_string());
        }
        let s = unsafe { CStr::from_ptr(guard.ptr) }
            .to_str()
            .map_err(|e| format!("in-process JSON UTF-8 error: {e}"))?
            .to_string();
        Ok(s)
    }

    /// Compile raw `.Wrela` source bytes in-process with zero subprocesses and zero temp files.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_bytes(
        &self,
        source: &[u8],
        trace: Option<&str>,
        strict_prod: bool,
        hot_kernels: &[String],
        entry_fn: Option<&str>,
        target: Option<&str>,
        kernel: Option<&str>,
        internal_core_ir: bool,
    ) -> Result<InProcessCompileOutput, String> {
        let trace_s = trace.unwrap_or("");
        let hot_s = hot_kernels.join(",");
        let entry_s = entry_fn.unwrap_or("");
        let target_s = target.unwrap_or("");
        let kernel_s = kernel.unwrap_or("");
        let mut guard = RawGuard {
            free_fn: self.free_raw,
            raw: WrelaFfiRawResult::default(),
            _marker: std::marker::PhantomData,
        };
        let ok = unsafe {
            (self.compile_raw)(
                source.as_ptr(),
                source.len(),
                trace_s.as_ptr() as *const c_char,
                trace_s.len(),
                u8::from(strict_prod),
                hot_s.as_ptr() as *const c_char,
                hot_s.len(),
                entry_s.as_ptr() as *const c_char,
                entry_s.len(),
                target_s.as_ptr() as *const c_char,
                target_s.len(),
                kernel_s.as_ptr() as *const c_char,
                kernel_s.len(),
                u8::from(internal_core_ir),
                &mut guard.raw,
            )
        };
        if ok != 1 {
            return Err("wrela_c_compile_raw failed".to_string());
        }
        let out = self.unpack_raw(&guard)?;
        if out.meta.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            return Err(format!(
                "in-process compile failed: {}",
                out.meta
            ));
        }
        Ok(out)
    }

    /// Run Phase 31 automatic `law` prover (`prove-laws`) in-process.
    pub fn prove_laws_bytes(&self, source: &[u8]) -> Result<ProveLawsReport, String> {
        let ptr = unsafe { (self.prove_laws)(source.as_ptr(), source.len()) };
        let s = self.unpack_json_str(ptr)?;
        serde_json::from_str(&s).map_err(|e| format!("parse prove-laws JSON: {e} (raw={s})"))
    }

    /// Run Phase 31 `check-law-cert` certificate verifier in-process.
    pub fn check_law_cert_bytes(
        &self,
        source: &[u8],
        law_name: &str,
        cert_json: &str,
    ) -> Result<CheckLawCertReport, String> {
        let ptr = unsafe {
            (self.check_law_cert)(
                source.as_ptr(),
                source.len(),
                law_name.as_ptr() as *const c_char,
                law_name.len(),
                cert_json.as_ptr() as *const c_char,
                cert_json.len(),
            )
        };
        let s = self.unpack_json_str(ptr)?;
        serde_json::from_str(&s).map_err(|e| format!("parse check-law-cert JSON: {e} (raw={s})"))
    }

    /// Run Phase 31 $O(1)$-memory reversible adjoint compiler (`lower-adjoint`) in-process.
    pub fn lower_adjoint_bytes(
        &self,
        source: &[u8],
        loss_probe: Option<&str>,
    ) -> Result<InProcessAdjointOutput, String> {
        let loss_s = loss_probe.unwrap_or("");
        let mut guard = RawGuard {
            free_fn: self.free_raw,
            raw: WrelaFfiRawResult::default(),
            _marker: std::marker::PhantomData,
        };
        let ok = unsafe {
            (self.lower_adjoint_raw)(
                source.as_ptr(),
                source.len(),
                loss_s.as_ptr() as *const c_char,
                loss_s.len(),
                &mut guard.raw,
            )
        };
        if ok != 1 {
            return Err("wrela_c_lower_adjoint_raw failed".to_string());
        }
        let raw_out = self.unpack_raw(&guard)?;
        let report: LowerAdjointReport = serde_json::from_value(raw_out.meta.clone())
            .map_err(|e| format!("parse lower-adjoint JSON: {e} (raw={})", raw_out.meta))?;
        Ok(InProcessAdjointOutput {
            report,
            wasm_bytes: raw_out.wasm_bytes,
            wgsl_source: raw_out.wgsl_source,
        })
    }

    /// Run Lean 4 declarative evaluator (`evalDeclStep` == `evalStep` == `evalWgslStep` ==
    /// `evalWasmCallMem`) in-process for 5-way hardware parity testing.
    pub fn eval_decl_bytes(
        &self,
        source: &[u8],
        state: &[u8],
        input: &[u8],
        ticks: u32,
    ) -> Result<serde_json::Value, String> {
        let ptr = unsafe {
            (self.eval_decl)(
                source.as_ptr(),
                source.len(),
                state.as_ptr(),
                state.len(),
                input.as_ptr(),
                input.len(),
                ticks,
            )
        };
        let s = self.unpack_json_str(ptr)?;
        serde_json::from_str(&s).map_err(|e| format!("parse eval-decl JSON: {e} (raw={s})"))
    }

    /// Invoke the Phase 32 top-level certified `compileWrelaEndToEnd` pipeline in-process.
    pub fn compile_end_to_end_bytes(
        &self,
        source: &[u8],
        strict_prod: bool,
        enable_par_wgsl: bool,
        enable_simd: bool,
    ) -> Result<InProcessCompileOutput, String> {
        let mut guard = RawGuard {
            free_fn: self.free_raw,
            raw: WrelaFfiRawResult::default(),
            _marker: std::marker::PhantomData,
        };
        let ok = unsafe {
            (self.compile_e2e_raw)(
                source.as_ptr(),
                source.len(),
                u8::from(strict_prod),
                u8::from(enable_par_wgsl),
                u8::from(enable_simd),
                &mut guard.raw,
            )
        };
        if ok != 1 {
            return Err("wrela_c_compile_end_to_end_raw failed".to_string());
        }
        let out = self.unpack_raw(&guard)?;
        if out.meta.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            return Err(format!("compileWrelaEndToEnd failed: {}", out.meta));
        }
        Ok(out)
    }
}
