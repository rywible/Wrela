//! Persistent Lean compiler. Each calling thread reuses a single framed worker.
use crate::invariant_solver::{CheckLawCertReport, LowerAdjointReport, ProveLawsReport};
use crate::oracle::{hex_encode, Operation, OracleClient, OracleReply, OracleWorker};
use std::{cell::RefCell, sync::OnceLock};

#[derive(Clone, Debug)]
pub struct WorkerCompileOutput {
    pub meta: serde_json::Value,
    pub wasm_bytes: Vec<u8>,
    pub wgsl_source: String,
}

/// Artifacts and verification report returned by the reversible AD worker.
#[derive(Clone, Debug)]
pub struct WorkerAdjointOutput {
    pub report: LowerAdjointReport,
    pub wasm_bytes: Vec<u8>,
    pub wgsl_source: String,
}

pub struct WorkerCompiler(OracleClient);

thread_local! {
    static SESSION: RefCell<Option<OracleWorker>> = const { RefCell::new(None) };
}

impl WorkerCompiler {
    pub fn global() -> Result<&'static Self, String> {
        static COMPILER: OnceLock<WorkerCompiler> = OnceLock::new();
        if let Some(c) = COMPILER.get() {
            return Ok(c);
        }
        let client = OracleClient::discover(None).map_err(|e| e.to_string())?;
        Ok(COMPILER.get_or_init(|| Self(client)))
    }

    fn call(&self, op: Operation, source: &[u8], options: &str) -> Result<OracleReply, String> {
        SESSION.with_borrow_mut(|slot| {
            if slot.is_none() {
                *slot = Some(self.0.spawn_worker().map_err(|e| e.to_string())?);
            }
            match slot.as_mut().unwrap().request(op, source, options) {
                Ok(r) if r.accepted => Ok(r),
                Ok(r) => Err(format!("oracle rejected {op:?}: {}", r.metadata)),
                Err(e) => {
                    *slot = None;
                    Err(e.to_string())
                }
            }
        })
    }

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
    ) -> Result<WorkerCompileOutput, String> {
        let kernels = hot_kernels.join(",");
        let fields = [
            if strict_prod { "strict" } else { "dev" },
            if internal_core_ir { "core" } else { "decl" },
            trace.unwrap_or("").trim(),
            &kernels,
            entry_fn.unwrap_or(""),
            target.unwrap_or("wasm"),
            kernel.unwrap_or(""),
        ];
        self.compile_request(Operation::Compile, source, &fields.join("\n"))
    }

    fn compile_request(
        &self,
        op: Operation,
        source: &[u8],
        options: &str,
    ) -> Result<WorkerCompileOutput, String> {
        let r = self.call(op, source, options)?;
        Ok(WorkerCompileOutput {
            meta: r.metadata,
            wasm_bytes: r.artifact,
            wgsl_source: r.wgsl_source,
        })
    }

    pub fn prove_laws_bytes(&self, source: &[u8]) -> Result<ProveLawsReport, String> {
        serde_json::from_value(self.call(Operation::Prove, source, "")?.metadata)
            .map_err(|e| e.to_string())
    }

    pub fn check_law_cert_bytes(
        &self,
        source: &[u8],
        law_name: &str,
        cert_json: &str,
    ) -> Result<CheckLawCertReport, String> {
        let reply = self.call(
            Operation::VerifyCert,
            source,
            &format!("{law_name}\n{cert_json}"),
        )?;
        serde_json::from_value(reply.metadata).map_err(|e| e.to_string())
    }

    pub fn lower_adjoint_bytes(
        &self,
        source: &[u8],
        loss_probe: Option<&str>,
    ) -> Result<WorkerAdjointOutput, String> {
        let r = self.call(Operation::LowerAdjoint, source, loss_probe.unwrap_or(""))?;
        Ok(WorkerAdjointOutput {
            report: serde_json::from_value(r.metadata).map_err(|e| e.to_string())?,
            wasm_bytes: r.artifact,
            wgsl_source: r.wgsl_source,
        })
    }

    pub fn eval_decl_bytes(
        &self,
        source: &[u8],
        state: &[u8],
        input: &[u8],
        ticks: u32,
    ) -> Result<serde_json::Value, String> {
        let options = format!("{}\n{}\n{ticks}", hex_encode(state), hex_encode(input));
        Ok(self
            .call(Operation::EvaluateAudit, source, &options)?
            .metadata)
    }

    pub fn compile_end_to_end_bytes(
        &self,
        source: &[u8],
        strict_prod: bool,
        enable_par_wgsl: bool,
        enable_simd: bool,
    ) -> Result<WorkerCompileOutput, String> {
        let bits = format!(
            "{}{}{}",
            strict_prod as u8, enable_par_wgsl as u8, enable_simd as u8
        );
        self.compile_request(Operation::CompileEndToEnd, source, &bits)
    }
}
