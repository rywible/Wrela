//! V2 multi-entry compute dispatch. Each pass is ordered before the tick update.
use crate::{
    host::{read_gpu_buffer, storage_entry},
    validate_wgsl_zero_float, GpuContext,
};
use serde_json::Value;
use wrela_abi::{CartridgeManifest, Field};

pub struct WrelaGpuSession {
    ctx: GpuContext,
    manifest: CartridgeManifest,
    buffers: Vec<wgpu::Buffer>,
    input: Vec<u8>,
    bindings: wgpu::BindGroup,
    paired: bool,
    passes: Vec<(wgpu::ComputePipeline, u32)>,
}

impl WrelaGpuSession {
    pub fn new(
        ctx: GpuContext,
        shader: &str,
        metadata: &Value,
        manifest: CartridgeManifest,
    ) -> Result<Self, String> {
        manifest.verify(shader.as_bytes(), metadata)?;
        validate_wgsl_zero_float(shader).map_err(|e| e.to_string())?;
        let l = manifest.layout();
        let groups = metadata["passes"]
            .as_array()
            .filter(|a| !a.is_empty())
            .ok_or("missing compute passes")?;
        let device = &ctx.device;
        let mut sizes = vec![l.input_bytes, l.state_bytes, l.output_bytes, l.table_bytes];
        match metadata["stepsPerDispatch"].as_u64() {
            Some(1) if metadata["scratchBinding"] == 4 => sizes.push(l.state_bytes),
            Some(1) if metadata["scratchBinding"].is_null() => (),
            Some(2) if groups.len() == 2 && metadata["midpointBinding"].as_u64() == Some(4) => {
                sizes.push(l.state_bytes);
                if metadata["enteringBinding"] == 5 {
                    if metadata["writesInput"] == true {
                        return Err("conflicting midpoint bindings".into());
                    }
                    sizes.push(l.state_bytes);
                } else if metadata["writesInput"] == true {
                    sizes.extend([l.input_bytes, l.output_bytes]);
                }
            }
            _ => return Err("invalid dispatch sequence".into()),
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
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("V2 world"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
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
        let entries: Vec<_> = (0..buffers.len() as u32)
            .map(|i| storage_entry(i, i == 3 || (i == 0 && metadata["writesInput"] != true)))
            .collect();
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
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
            layout: &bgl,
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
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(&name),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(&name),
                    compilation_options: Default::default(),
                    cache: None,
                });
                (pipeline, n)
            })
            .collect();
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(e.to_string());
        }
        Ok(Self {
            ctx,
            manifest,
            buffers,
            input: vec![0; l.input_bytes],
            bindings,
            paired: metadata["stepsPerDispatch"] == 2,
            passes,
        })
    }

    pub fn write_state(&self, state: &[u8]) -> Result<(), String> {
        if state.len() != self.manifest.layout().state_bytes {
            return Err("wrong state size".into());
        }
        self.ctx.queue.write_buffer(&self.buffers[1], 0, state);
        Ok(())
    }

    pub fn push_channel(&mut self, name: &str, msg: &[u8]) -> Result<bool, String> {
        self.input = self.read_input()?;
        let pushed = self.manifest.push_channel(&mut self.input, name, msg)?;
        if pushed {
            self.ctx
                .queue
                .write_buffer(&self.buffers[0], 0, &self.input);
        }
        Ok(pushed)
    }

    /// Execute complete dispatch sequences. The ordinary shader commits
    /// one step per sequence. A tiled artifact commits a pair.
    pub fn run(&self, sequences: u32) {
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        for _ in 0..sequences {
            // Instrumented pairs preserve all untouched bytes and expose
            // first-step stores, even if the second step cancels them.
            if self.paired {
                let sources = if self.buffers.len() == 6 {
                    [1, 1, 2]
                } else {
                    [1, 0, 2]
                };
                for (mid, source) in self.buffers[4..].iter().zip(sources) {
                    encoder.copy_buffer_to_buffer(&self.buffers[source], 0, mid, 0, mid.size());
                }
            }
            for (pipeline, n) in &self.passes {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bindings, &[]);
                pass.dispatch_workgroups(*n, 1, 1);
            }
        }
        self.ctx.queue.submit(Some(encoder.finish()));
    }

    /// Wait for completion without mapping a buffer or transferring state.
    pub fn wait(&self) {
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
    }

    pub fn storage_bytes(&self) -> u64 {
        self.buffers.iter().map(wgpu::Buffer::size).sum()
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
        if self.buffers.len() < 7 {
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
