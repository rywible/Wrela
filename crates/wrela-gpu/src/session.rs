//! V2 multi-entry compute dispatch. Each pass is ordered before the tick update.
use crate::{
    host::{map_and_read_buffer, read_gpu_buffer, storage_entry},
    validate_wgsl_zero_float, GpuContext,
};
mod operands;

use operands::Operands;
use serde_json::Value;
use std::{collections::VecDeque, sync::Arc};
use wrela_abi::{CartridgeManifest, Field};

/// The watch loop owns this small cache. Entries never contain buffers,
/// bind groups, command encoders, readbacks, or previous verdicts.
#[derive(Default)]
pub struct PipelineCache(VecDeque<Cached>);

struct Cached {
    program: Arc<Program>,
    full_metadata: Value,
}

struct Program {
    device: Arc<wgpu::Device>,
    source: Box<str>,
    metadata: Value,
    manifest: Arc<CartridgeManifest>,
    layout: wgpu::BindGroupLayout,
    passes: Vec<(wgpu::ComputePipeline, u32)>,
}

impl Program {
    fn matches(
        &self,
        ctx: &GpuContext,
        source: &str,
        metadata: &Value,
        manifest: &CartridgeManifest,
    ) -> bool {
        Arc::ptr_eq(&self.device, &ctx.device)
            && self.source.as_ref() == source
            && self.metadata == *metadata
            && self.manifest.same_manifest(manifest)
    }
}

/// A split pair has two ordered sweeps sharing exactly one dispatch at
/// their junction, followed by the header update. Only the junction
/// transfers words between invocations. Other phases use full columns.
fn check_paired_cut(meta: &Value, groups: &[Value]) -> Result<(), String> {
    let cut = &meta["pairedCut"];
    let n = groups.len() / 2;
    if n < 2
        || groups.len() % 2 != 0
        || cut["rows"].as_u64() != Some(n as u64)
        || cut["sharedPass"].as_u64() != Some((n - 1) as u64)
        || cut["laneXor"] != 1
        || meta["midpointBinding"] != 4
        || meta["writesInput"] != false
        || !meta["enteringBinding"].is_null()
        || !meta["scratchBinding"].is_null()
        || !meta["tileOperands"].is_null()
        || meta["dispatches"].as_u64() != Some((groups.len() - 1) as u64)
        || meta["stepsPerDispatch"] != 2
    {
        return Err("invalid paired cut".into());
    }
    let lanes = cut["lanes"]
        .as_u64()
        .filter(|x| (2..=65535 * 256).contains(x))
        .ok_or("invalid cut lanes")?;
    let rows = meta["regions"].as_array().ok_or("missing cut rows")?;
    if rows.len() != n || rows.iter().any(|row| row["card"].as_u64() != Some(lanes)) {
        return Err("paired cut disagrees with row cardinality".into());
    }
    for (i, pass) in groups.iter().enumerate() {
        let tick = i + 1 == groups.len();
        let shared = pass["sharedBytes"].as_u64().ok_or("missing shared size")?;
        if pass["workgroupSize"] != (if tick { 1 } else { 256 })
            || pass["workgroups"].as_u64() != Some(if tick { 1 } else { lanes.div_ceil(256) })
            || if i == n - 1 {
                !(1024..=16384).contains(&shared) || shared % 1024 != 0
            } else {
                shared != 0
            }
        {
            return Err(format!("invalid dispatch at paired pass {i}"));
        }
    }
    Ok(())
}

/// One complete device observation in the same segment order as the worker.
pub struct GpuFrame {
    bytes: Vec<u8>,
    state_end: usize,
    input_end: usize,
}

impl GpuFrame {
    pub fn state(&self) -> &[u8] {
        &self.bytes[..self.state_end]
    }
    pub fn input(&self) -> &[u8] {
        &self.bytes[self.state_end..self.input_end]
    }
    pub fn output(&self) -> &[u8] {
        &self.bytes[self.input_end..]
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

pub struct WrelaGpuSession {
    ctx: GpuContext,
    manifest: Arc<CartridgeManifest>,
    buffers: Vec<wgpu::Buffer>,
    input: Vec<u8>,
    bindings: wgpu::BindGroup,
    paired: bool,
    program: Arc<Program>,
    reused: bool,
    code_reused: bool,
    midpoint_sources: Vec<usize>,
    preparation: Value,
}

impl WrelaGpuSession {
    pub fn new(
        ctx: GpuContext,
        shader: &str,
        metadata: &Value,
        manifest: CartridgeManifest,
    ) -> Result<Self, String> {
        Self::new_with_cache(ctx, shader, metadata, manifest, None)
    }

    pub fn new_with_cache(
        ctx: GpuContext,
        shader: &str,
        metadata: &Value,
        manifest: CartridgeManifest,
        cache: Option<&mut PipelineCache>,
    ) -> Result<Self, String> {
        let start = std::time::Instant::now();
        manifest.verify(shader.as_bytes(), metadata)?;
        let manifest = Arc::new(manifest);
        let inputs = Operands::parse(
            metadata,
            ctx.device.limits().max_storage_buffer_binding_size as usize,
        )?;
        let mut previous = None;
        let mut hit = None;
        if let Some(c) = &cache {
            for (index, record) in c.0.iter().enumerate() {
                if record
                    .program
                    .matches(&ctx, shader, &inputs.descriptor, &manifest)
                {
                    hit = Some(record.program.clone());
                    if record.full_metadata == *metadata {
                        previous = Some(index);
                        break;
                    }
                }
            }
        }
        let code_reused = hit.is_some();
        if !code_reused {
            validate_wgsl_zero_float(shader).map_err(|e| e.to_string())?;
        }
        let audit_us = start.elapsed().as_micros() as u64;
        let l = manifest.layout();
        let groups = metadata["passes"]
            .as_array()
            .filter(|a| !a.is_empty())
            .ok_or("missing compute passes")?;
        let device = &ctx.device;
        let mut sizes = vec![l.input_bytes, l.state_bytes, l.output_bytes, l.table_bytes];
        let mut midpoint_sources = Vec::new();
        if !metadata["pairedCut"].is_null() {
            check_paired_cut(metadata, groups)?;
            sizes.push(l.state_bytes);
            midpoint_sources.push(1);
        } else {
            match metadata["stepsPerDispatch"].as_u64() {
                Some(1) if metadata["scratchBinding"] == 4 => sizes.push(l.state_bytes),
                Some(1) if metadata["scratchBinding"].is_null() => (),
                Some(2) if (2..=3).contains(&groups.len()) && metadata["midpointBinding"] == 4 => {
                    sizes.push(l.state_bytes);
                    midpoint_sources.push(1);
                    let io = metadata["writesInput"]
                        .as_bool()
                        .ok_or("missing channel effect")?;
                    if io {
                        sizes.extend([l.input_bytes, l.output_bytes]);
                        midpoint_sources.extend([0, 2]);
                    }
                    // A cross-workgroup halo reads an immutable entering state.
                    // Midpoint ring buffers, when needed, precede that binding.
                    let entering = &metadata["enteringBinding"];
                    if !entering.is_null() {
                        if entering.as_u64() != Some(sizes.len() as u64)
                            || (io && groups.len() != 3)
                        {
                            return Err("conflicting midpoint bindings".into());
                        }
                        sizes.push(l.state_bytes);
                        midpoint_sources.push(1);
                    } else if groups.len() == 3 {
                        return Err("missing entering snapshot for split pass".into());
                    }
                    if groups.len() == 3 && groups[1]["workgroups"] != 1 {
                        return Err("resident consumer must have one workgroup".into());
                    }
                }
                _ => return Err("invalid dispatch sequence".into()),
            }
        }
        if !inputs.bytes.is_empty() {
            if sizes.len() != 5 {
                return Err("invalid operand position".into());
            }
            sizes.push(inputs.bytes.len());
        }
        if metadata["dispatches"].as_u64() != Some((groups.len() - 1) as u64) {
            return Err("incomplete dispatch sequence".into());
        }
        if sizes
            .iter()
            .any(|&n| n > device.limits().max_storage_buffer_binding_size as usize)
        {
            return Err("segment exceeds device binding limit".into());
        }
        let workgroups = groups
            .iter()
            .map(|g| {
                g["workgroups"]
                    .as_u64()
                    .filter(|&n| {
                        n > 0 && n <= device.limits().max_compute_workgroups_per_dimension as u64
                    })
                    .map(|n| n as u32)
                    .ok_or("invalid dispatch count")
            })
            .collect::<Result<Vec<_>, _>>()?;
        if workgroups.last() != Some(&1) {
            return Err("invalid tick dispatch".into());
        }
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut entry_us = Vec::new();
        let mut module_us = 0;
        let program = if let Some(hit) = hit {
            hit
        } else {
            let module_start = std::time::Instant::now();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("V2 world"),
                source: wgpu::ShaderSource::Wgsl(shader.into()),
            });
            module_us = module_start.elapsed().as_micros() as u64;
            let entries: Vec<_> = (0..sizes.len() as u32)
                .map(|i| {
                    storage_entry(
                        i,
                        i == 3
                            || (i == 5 && !inputs.bytes.is_empty())
                            || (i == 0 && metadata["writesInput"] != true),
                    )
                })
                .collect();
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let passes = workgroups
                .into_iter()
                .enumerate()
                .map(|(i, n)| {
                    let name = if i + 1 == groups.len() {
                        "advance_tick".into()
                    } else {
                        format!("pass_{i}")
                    };
                    let entry_start = std::time::Instant::now();
                    let pipeline =
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(&name),
                            layout: Some(&layout),
                            module: &module,
                            entry_point: Some(&name),
                            compilation_options: Default::default(),
                            cache: None,
                        });
                    entry_us.push(entry_start.elapsed().as_micros() as u64);
                    (pipeline, n)
                })
                .collect();
            Arc::new(Program {
                device: ctx.device.clone(),
                source: shader.into(),
                manifest: manifest.clone(),
                metadata: inputs.descriptor,
                layout: bgl,
                passes,
            })
        };
        let buffers: Vec<_> = sizes
            .into_iter()
            .map(|size| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: size as u64,
                    mapped_at_creation: false,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                })
            })
            .collect();
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &program.layout,
            entries: &entries,
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(e.to_string());
        }
        let operand_bytes = inputs.bytes.len();
        if operand_bytes > 0 {
            ctx.queue.write_buffer(&buffers[5], 0, &inputs.bytes);
        }
        if let Some(cache) = cache {
            if let Some(index) = previous {
                // Promote both halves of a verified undo. FIFO used to
                // discard this pair on the next unrelated edit.
                cache.0.make_contiguous()[..=index].rotate_right(1);
            } else {
                cache.0.push_front(Cached {
                    program: program.clone(),
                    full_metadata: metadata.clone(),
                });
                cache.0.truncate(4);
            }
        }
        Ok(Self {
            ctx,
            manifest,
            buffers,
            input: vec![0; l.input_bytes],
            bindings,
            paired: metadata["stepsPerDispatch"] == 2,
            program,
            reused: previous.is_some(),
            code_reused,
            midpoint_sources,
            preparation: serde_json::json!({
                "pipelineReused":code_reused,
                "operandBytes":operand_bytes,
                "totalUs":start.elapsed().as_micros() as u64,
                "validationUs":audit_us,
                "moduleUs":module_us,
                "entriesUs":entry_us
            }),
        })
    }

    pub fn preparation(&self) -> &Value {
        &self.preparation
    }

    pub fn reused_pipeline(&self) -> bool {
        self.code_reused
    }

    pub fn reused_program(&self) -> bool {
        self.reused
    }

    pub fn write_state(&self, state: &[u8]) -> Result<(), String> {
        if state.len() != self.manifest.layout().state_bytes {
            return Err("wrong state size".into());
        }
        self.ctx.queue.write_buffer(&self.buffers[1], 0, state);
        Ok(())
    }

    /// Restore only a validated boundary. Input and output ring cursors and
    /// payloads are as persistent as the state bytes.
    pub fn write_frame(&mut self, state: &[u8], input: &[u8], output: &[u8]) -> Result<(), String> {
        let l = self.manifest.layout();
        if state.len() != l.state_bytes
            || input.len() != l.input_bytes
            || output.len() != l.output_bytes
        {
            return Err("incompatible GPU frame".into());
        }
        self.input.copy_from_slice(input);
        for (i, bytes) in [input, state, output].into_iter().enumerate() {
            self.ctx.queue.write_buffer(&self.buffers[i], 0, bytes);
        }
        Ok(())
    }

    pub fn push_channel(&mut self, name: &str, msg: &[u8]) -> Result<bool, String> {
        self.push_channels([(name, msg)])
    }

    /// Apply one ordered batch to the last committed input ring. A failed
    /// push discards this staging copy before anything reaches the queue.
    pub fn push_channels<'a>(
        &mut self,
        batch: impl IntoIterator<Item = (&'a str, &'a [u8])>,
    ) -> Result<bool, String> {
        self.input = self.read_input()?;
        for (name, msg) in batch {
            if !self.manifest.push_channel(&mut self.input, name, msg)? {
                return Ok(false);
            }
        }
        self.ctx
            .queue
            .write_buffer(&self.buffers[0], 0, &self.input);
        Ok(true)
    }

    /// Execute complete dispatch sequences. The ordinary shader commits
    /// one step per sequence. A tiled artifact commits a pair.
    pub fn run(&self, sequences: u32) {
        // Bound passes per command buffer so long horizons (e.g. 1,000 ticks)
        // never exceed Metal/WebGPU per-encoder limits.
        const MAX_SEQUENCES_PER_SUBMIT: u32 = 64;
        let mut remaining = sequences;
        while remaining > 0 {
            let batch = remaining.min(MAX_SEQUENCES_PER_SUBMIT);
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            for _ in 0..batch {
                // Instrumented pairs preserve all untouched bytes and expose
                // first-step stores, even if the second step cancels them.
                if self.paired {
                    for (slot, &source) in self.midpoint_sources.iter().enumerate() {
                        let mid = &self.buffers[4 + slot];
                        encoder.copy_buffer_to_buffer(&self.buffers[source], 0, mid, 0, mid.size());
                    }
                }
                for (pipeline, n) in &self.program.passes {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &self.bindings, &[]);
                    pass.dispatch_workgroups(*n, 1, 1);
                }
            }
            self.ctx.queue.submit(Some(encoder.finish()));
            remaining -= batch;
        }
    }

    /// Wait for completion without mapping a buffer or transferring state.
    pub fn wait(&self) {
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
    }

    pub fn storage_bytes(&self) -> u64 {
        self.buffers.iter().map(wgpu::Buffer::size).sum()
    }

    /// One submission and one map for all three segments of a commit.
    /// Keep the source buffers distinct, including both midpoint rings.
    fn read_segments(&self, ids: [usize; 3]) -> Result<GpuFrame, String> {
        let buffers = ids.map(|i| &self.buffers[i]);
        let size: u64 = buffers.iter().map(|b| b.size()).sum();
        let GpuContext { device, queue, .. } = &self.ctx;
        let bytes = if size <= device.limits().max_buffer_size {
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wrela-frame-readback"),
                size,
                mapped_at_creation: false,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut offset = 0;
            for src in buffers {
                encoder.copy_buffer_to_buffer(src, 0, &staging, offset, src.size());
                offset += src.size();
            }
            queue.submit(Some(encoder.finish()));
            map_and_read_buffer(device, &staging, size).map_err(|e| e.to_string())?
        } else {
            // A device may admit each binding without admitting their sum.
            let mut all = Vec::with_capacity(size as usize);
            for src in buffers {
                let page =
                    read_gpu_buffer(device, queue, src, src.size()).map_err(|e| e.to_string())?;
                all.extend_from_slice(&page);
            }
            all
        };
        let l = self.manifest.layout();
        Ok(GpuFrame {
            bytes,
            state_end: l.state_bytes,
            input_end: l.state_bytes + l.input_bytes,
        })
    }

    pub fn read_frame(&self) -> Result<GpuFrame, String> {
        self.read_segments([1, 0, 2])
    }

    pub fn read_midpoint_frame(&self) -> Result<GpuFrame, String> {
        if !self.paired {
            return Err("not a paired dispatch".into());
        }
        self.read_segments(if self.midpoint_sources.len() < 3 {
            [4, 0, 2]
        } else {
            [4, 5, 6]
        })
    }

    pub fn read_midpoint(&self) -> Result<Vec<u8>, String> {
        if !self.paired {
            return Err("not a paired dispatch".into());
        }
        let mid = &self.buffers[4];
        read_gpu_buffer(&self.ctx.device, &self.ctx.queue, mid, mid.size())
            .map_err(|e| e.to_string())
    }

    pub fn read_midpoint_io(&self) -> Result<(Vec<u8>, Vec<u8>), String> {
        if !self.paired {
            return Err("not a paired dispatch".into());
        }
        // Without a channel effect, both boundaries have identical I/O.
        if self.midpoint_sources.len() < 3 {
            return Ok((self.read_input()?, self.read_output()?));
        }
        let read = |buf: &wgpu::Buffer| {
            read_gpu_buffer(&self.ctx.device, &self.ctx.queue, buf, buf.size())
                .map_err(|e| e.to_string())
        };
        Ok((read(&self.buffers[5])?, read(&self.buffers[6])?))
    }

    pub fn read_input(&self) -> Result<Vec<u8>, String> {
        read_gpu_buffer(
            &self.ctx.device,
            &self.ctx.queue,
            &self.buffers[0],
            self.manifest.layout().input_bytes as u64,
        )
        .map_err(|e| e.to_string())
    }

    pub fn read_output(&self) -> Result<Vec<u8>, String> {
        read_gpu_buffer(
            &self.ctx.device,
            &self.ctx.queue,
            &self.buffers[2],
            self.manifest.layout().output_bytes as u64,
        )
        .map_err(|e| e.to_string())
    }

    pub fn read_state(&self) -> Result<Vec<u8>, String> {
        read_gpu_buffer(
            &self.ctx.device,
            &self.ctx.queue,
            &self.buffers[1],
            self.manifest.layout().state_bytes as u64,
        )
        .map_err(|e| e.to_string())
    }

    pub fn read_probe(
        &self,
        name: &str,
        evaluator: &mut impl crate::ProbeEvaluator,
    ) -> Result<Value, String> {
        evaluator.evaluate_probe(
            &self.manifest,
            name,
            &self.read_state()?,
            &self.input,
            &self.read_output()?,
        )
    }
    pub fn read_field<T: Field>(&self, name: &str, index: usize) -> Result<T, String> {
        self.manifest.read_field(&self.read_state()?, name, index)
    }
}

#[cfg(test)]
mod cut_tests {
    use super::check_paired_cut;
    use serde_json::json;

    #[test]
    fn paired_cut_rejects_bad_ownership_or_missing_dispatch() {
        let ordinary = json!({"workgroups":2,"workgroupSize":256,"sharedBytes":0});
        let shared = json!({"workgroups":2,"workgroupSize":256,"sharedBytes":2048});
        let tick = json!({"workgroups":1,"workgroupSize":1,"sharedBytes":0});
        let groups = vec![ordinary.clone(), shared, ordinary, tick];
        let meta = json!({"stepsPerDispatch":2,"midpointBinding":4,"writesInput":false,
            "regions":[{"card":257},{"card":257}],
            "dispatches":3, "pairedCut":{"rows":2,"lanes":257,"sharedPass":1,"laneXor":1}});
        check_paired_cut(&meta, &groups).unwrap();
        assert!(check_paired_cut(&meta, &groups[1..]).is_err());
        for (field, value) in [
            ("rows", 3),
            ("lanes", 256),
            ("lanes", 258),
            ("laneXor", 0),
            ("sharedPass", 2),
        ] {
            let mut bad = meta.clone();
            bad["pairedCut"][field] = json!(value);
            assert!(check_paired_cut(&bad, &groups).is_err(), "{field}");
        }
        for (i, field, value) in [
            (1, "sharedBytes", 0),
            (1, "sharedBytes", 17408),
            (0, "workgroups", 1),
            (2, "workgroups", 3),
            (3, "workgroupSize", 256),
        ] {
            let mut bad = groups.clone();
            bad[i][field] = json!(value);
            assert!(check_paired_cut(&meta, &bad).is_err(), "{field} at {i}");
        }
    }
}
