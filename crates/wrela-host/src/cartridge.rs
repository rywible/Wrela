use crate::{MemoryLayout, WrelaHost, WrelaInstance, WrelaModule};
use serde_json::Value;
use std::{collections::VecDeque, sync::Arc};
use wrela_abi::{CartridgeManifest, Field};

impl From<wrela_abi::Layout> for MemoryLayout {
    fn from(l: wrela_abi::Layout) -> Self {
        Self {
            state_bytes: l.state_bytes,
            input_bytes: l.input_bytes,
            table_bytes: l.table_bytes,
            output_bytes: l.output_bytes,
            eval_bytes: l.eval_bytes,
            scratch_bytes: l.scratch_bytes,
            max_ast_nodes: l.max_ast_nodes,
        }
    }
}

impl WrelaHost {
    /// Bind the oracle's compiled artifact to its layout before Wasmtime instantiation.
    pub fn instantiate_cartridge(
        &self,
        wasm: &[u8],
        metadata: &Value,
        manifest: CartridgeManifest,
    ) -> Result<WrelaInstance, String> {
        manifest.verify(wasm, metadata)?;
        self.compile(wasm)
            .map_err(|e| e.to_string())?
            .bind_cartridge(Arc::new(manifest))
    }
}

impl WrelaModule {
    fn bind_cartridge(&self, manifest: Arc<CartridgeManifest>) -> Result<WrelaInstance, String> {
        let mut instance = self
            .instantiate_with_layout(manifest.layout().into())
            .map_err(|e| e.to_string())?;
        let step = instance
            .instance
            .get_typed_func::<i32, i32>(&mut instance.store, "step")
            .map_err(|e| format!("invalid V2 step export: {e}"))?;
        instance.manifest = Some((manifest, step));
        Ok(instance)
    }
}

struct Compiled {
    module: WrelaModule,
    bytes: Box<[u8]>,
    metadata: Value,
    manifest: Arc<CartridgeManifest>,
}

/// Local to one watch worker. A hit saves compilation only. Every check
/// gets a fresh store, memory, fuel counter and bound step function.
#[derive(Default)]
pub struct ModuleCache(VecDeque<Compiled>);

impl ModuleCache {
    pub fn instantiate(
        &mut self,
        wasm: &[u8],
        metadata: &Value,
        manifest: CartridgeManifest,
    ) -> Result<(WrelaInstance, bool), String> {
        manifest.verify(wasm, metadata)?;
        let manifest = Arc::new(manifest);
        if let Some(index) = self.0.iter().position(|entry| {
            entry.bytes.as_ref() == wasm
                && entry.metadata == *metadata
                && entry.manifest.same_manifest(&manifest)
        }) {
            // Undo may be the most recent program even after many distinct
            // edits. Keep the recency order of every other candidate.
            let instance = self.0[index].module.bind_cartridge(manifest)?;
            self.0.make_contiguous()[..=index].rotate_right(1);
            return Ok((instance, true));
        }
        let host = WrelaHost::with_layout(manifest.layout().into()).map_err(|e| e.to_string())?;
        let module = host.compile(wasm).map_err(|e| e.to_string())?;
        let instance = module.bind_cartridge(manifest.clone())?;
        self.0.truncate(3);
        self.0.push_front(Compiled {
            bytes: wasm.into(),
            metadata: metadata.clone(),
            module,
            manifest,
        });
        Ok((instance, false))
    }
}

impl WrelaInstance {
    pub fn manifest(&self) -> Result<&CartridgeManifest, String> {
        self.manifest
            .as_ref()
            .map(|(manifest, _)| manifest.as_ref())
            .ok_or_else(|| "instance has no manifest".into())
    }
    pub fn read_field<T: Field>(&self, name: &str, index: usize) -> Result<T, String> {
        self.manifest()?.read_field(self.state(), name, index)
    }
    pub fn read_probe(
        &self,
        name: &str,
        evaluator: &mut impl crate::ProbeEvaluator,
    ) -> Result<Value, String> {
        evaluator.evaluate_probe(
            self.manifest()?,
            name,
            self.state(),
            self.input(),
            self.output(),
        )
    }
    pub fn push_channel(&mut self, name: &str, msg: &[u8]) -> Result<bool, String> {
        let (manifest, _) = self.manifest.as_ref().ok_or("instance has no manifest")?;
        let start = self.layout.input_offset();
        manifest.push_channel(
            &mut self.memory.data_mut(&mut self.store)[start..start + self.layout.input_bytes],
            name,
            msg,
        )
    }
    /// V2 keeps the logical tick in the first word of the state header.
    pub fn step_v2(&mut self, fuel: u64) -> Result<u64, String> {
        let tick = u32::from_le_bytes(self.state()[..4].try_into().unwrap());
        // ABI validation and typed export lookup happen at instantiation.
        // This path returns fuel only. Hashing state is an explicit observation.
        let (_, step) = self.manifest.as_ref().ok_or("missing V2 step")?;
        self.store.set_fuel(fuel).map_err(|e| e.to_string())?;
        let status = step
            .call(&mut self.store, tick as i32)
            .map_err(|e| e.to_string())?;
        if status != 0 {
            return Err(format!("V2 step returned {status} at tick {tick}"));
        }
        let remaining = self.store.get_fuel().map_err(|e| e.to_string())?;
        Ok(fuel.saturating_sub(remaining))
    }
}
