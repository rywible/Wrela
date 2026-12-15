//! Stateful reference execution for all worlds handled by the typed evaluator.
pub mod live;
pub mod tape;
use crate::oracle::{Operation, OracleWorker};
use serde_json::Value;
use wrela_host::{CartridgeManifest, Field};

pub struct World<'a> {
    worker: &'a mut OracleWorker,
    src: &'a [u8],
    pub manifest: CartridgeManifest,
    memory: Vec<u8>,
    observations: Value,
    elapsed: u64,
}
impl<'a> World<'a> {
    pub fn load(worker: &'a mut OracleWorker, src: &'a [u8]) -> Result<Self, String> {
        Self::initialize(worker, src, Operation::RunV2)
    }

    /// Construct the typed initial memory and require a decoded independent
    /// schedule in the same request. Zero committed transitions still means
    /// zero samples, even when a law is false at the initial boundary.
    pub fn load_checked(worker: &'a mut OracleWorker, src: &'a [u8]) -> Result<Self, String> {
        Self::initialize(worker, src, Operation::CrossCheckV2)
    }

    fn initialize(
        worker: &'a mut OracleWorker,
        src: &'a [u8],
        initial: Operation,
    ) -> Result<Self, String> {
        let abi = worker
            .request(Operation::Inspect, src, "abi")
            .map_err(|e| e.to_string())?;
        if !abi.accepted {
            return Err(abi.metadata.to_string());
        }
        let manifest = CartridgeManifest::parse(&abi.metadata)?;
        let mut world = Self {
            worker,
            src,
            manifest,
            memory: Vec::new(),
            observations: Value::Null,
            elapsed: 0,
        };
        world.execute(0, initial)?;
        Ok(world)
    }
    pub fn run(&mut self, ticks: u32) -> Result<&Value, String> {
        self.execute(ticks, Operation::RunV2)
    }
    /// Compare typed execution, ParIR, and the decoded Wasm model in Lean.
    pub fn cross_check(&mut self, ticks: u32) -> Result<&Value, String> {
        self.execute(ticks, Operation::CrossCheckV2)
    }
    /// Compare typed and parallel execution, including worlds with sequential kernels.
    pub fn check_par(&mut self, ticks: u32) -> Result<&Value, String> {
        self.execute(ticks, Operation::CheckParV2)
    }
    fn execute(&mut self, ticks: u32, op: Operation) -> Result<&Value, String> {
        let l = self.manifest.layout();
        let mut data = ticks.to_le_bytes().to_vec();
        data.extend_from_slice(&self.memory);
        let reply = self
            .worker
            .request_bytes(op, self.src, &data)
            .map_err(|e| e.to_string())?;
        if !reply.accepted
            || reply.metadata["abiHash"].as_u64() != Some(self.manifest.abi_hash())
            || reply.artifact.len() != l.state_bytes + l.input_bytes + l.output_bytes
        {
            return Err(format!("invalid evaluation result: {}", reply.metadata));
        }
        // Step coverage describes this request. Law history belongs to the
        // entire continuation, including previous requests and zero-step reads.
        let mut observations = reply.metadata;
        let elapsed = self
            .elapsed
            .checked_add(u64::from(ticks))
            .ok_or("step overflow")?;
        observations["lawHistory"] = observations["lawMonitor"].clone();
        let samples = observations["lawHistory"]
            .as_object_mut()
            .ok_or("missing law monitor")?;
        let previous = self.observations["lawHistory"].as_object();
        if previous.is_some_and(|p| p.len() != samples.len()) {
            return Err("changed law coverage".into());
        }
        let mut failed = false;
        for (name, sample) in samples {
            let count = sample["samples"]
                .as_u64()
                .filter(|&n| n <= u64::from(ticks))
                .ok_or("invalid law count")?;
            let first = sample
                .get("firstFailedStep")
                .ok_or("missing failure evidence")?;
            let mut failure = if first.is_null() {
                None
            } else {
                let step = first
                    .as_u64()
                    .filter(|&n| count > 0 && n > 0 && n <= u64::from(ticks))
                    .ok_or("invalid failure step")?;
                Some(self.elapsed + step)
            };
            if let Some(prior) = previous {
                let old = prior.get(name).ok_or("changed law identity")?;
                let old_count = old["samples"].as_u64().ok_or("missing previous count")?;
                sample["samples"] = (old_count + count).into();
                failure = old["firstFailedStep"].as_u64().or(failure);
            }
            failed |= failure.is_some();
            sample["firstFailedStep"] = failure.into();
        }
        let endpoints = observations["laws"]
            .as_object()
            .ok_or("missing law values")?;
        let monitor = observations["lawHistory"]
            .as_object()
            .ok_or("missing law history")?;
        if endpoints.len() != monitor.len()
            || !endpoints
                .iter()
                .all(|(k, v)| monitor.contains_key(k) && v.is_boolean())
        {
            return Err("endpoint law coverage differs from monitor".into());
        }
        let endpoint_failed = endpoints.values().any(|v| v == false);
        observations["lawViolation"] = failed.into();
        // An explicit read between samples can find a second, different
        // failure. It does not create a synthetic sample on a slow clock.
        observations["endpointViolation"] = endpoint_failed.into();
        observations["ok"] = (!failed && !endpoint_failed).into();
        observations["elapsedSteps"] = elapsed.into();
        self.elapsed = elapsed;
        self.memory = reply.artifact;
        self.observations = observations;
        Ok(&self.observations)
    }
    pub fn observations(&self) -> &Value {
        &self.observations
    }
    pub fn state(&self) -> &[u8] {
        &self.memory[..self.manifest.layout().state_bytes]
    }
    pub fn input(&self) -> &[u8] {
        let l = self.manifest.layout();
        &self.memory[l.state_bytes..l.state_bytes + l.input_bytes]
    }
    pub fn output(&self) -> &[u8] {
        &self.memory[self.memory.len() - self.manifest.layout().output_bytes..]
    }
    pub fn read_field<T: Field>(&self, name: &str, index: usize) -> Result<T, String> {
        self.manifest.read_field(self.state(), name, index)
    }
    pub fn push_channel(&mut self, name: &str, msg: &[u8]) -> Result<bool, String> {
        let l = self.manifest.layout();
        self.manifest.push_channel(
            &mut self.memory[l.state_bytes..l.state_bytes + l.input_bytes],
            name,
            msg,
        )
    }
    pub fn read_probe(&self, name: &str) -> Result<&Value, String> {
        self.manifest.probe_type(name)?;
        self.observations["probes"]
            .get(name)
            .ok_or_else(|| format!("missing probe {name}"))
    }
}

impl wrela_host::ProbeEvaluator for World<'_> {
    fn evaluate_probe(
        &mut self,
        manifest: &CartridgeManifest,
        name: &str,
        state: &[u8],
        input: &[u8],
        output: &[u8],
    ) -> Result<Value, String> {
        let l = self.manifest.layout();
        if !self.manifest.same_manifest(manifest)
            || state.len() != l.state_bytes
            || input.len() != l.input_bytes
            || output.len() != l.output_bytes
        {
            return Err("incompatible probe snapshot".into());
        }
        manifest.probe_type(name)?;
        let mut data = 0u32.to_le_bytes().to_vec();
        data.extend_from_slice(state);
        data.extend_from_slice(input);
        data.extend_from_slice(output);
        let r = self
            .worker
            .request_bytes(Operation::RunV2, self.src, &data)
            .map_err(|e| e.to_string())?;
        if !r.accepted || r.metadata["abiHash"].as_u64() != Some(manifest.abi_hash()) {
            return Err(format!("probe evaluation failed: {}", r.metadata));
        }
        r.metadata["probes"]
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing probe {name}"))
    }
}
