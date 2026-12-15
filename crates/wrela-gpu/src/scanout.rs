//! Read-only rendering of the exact-mode scene compiled by the Lean worker.
use crate::{host::read_gpu_buffer, validate_wgsl_zero_float, GpuContext};
use serde_json::Value;

pub(crate) fn scanout_pitch(width: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    (width * 4).div_ceil(align) * align
}

pub(crate) fn copy_pixels(
    encoder: &mut wgpu::CommandEncoder,
    buffer: &wgpu::Buffer,
    target: &wgpu::Texture,
) {
    encoder.copy_buffer_to_texture(
        wgpu::TexelCopyBufferInfo {
            buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(scanout_pitch(target.width())),
                rows_per_image: Some(target.height()),
            },
        },
        target.as_image_copy(),
        target.size(),
    );
}

pub struct Scanout {
    ctx: GpuContext,
    width: u32,
    height: u32,
    pixels: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
}

impl Scanout {
    pub fn new(ctx: GpuContext, shader: &[u8], info: &Value) -> Result<Self, String> {
        if info["scanoutCert"] != true
            || info["deltaLsb"] != 0
            || info["artifactHash"].as_u64() != Some(wrela_abi::fingerprint(shader))
        {
            return Err("invalid scanout artifact".into());
        }
        let source = std::str::from_utf8(shader).map_err(|e| e.to_string())?;
        validate_wgsl_zero_float(source).map_err(|e| e.to_string())?;
        let dimension = |key: &str| {
            info[key]
                .as_u64()
                .filter(|v| (1..=8192).contains(v))
                .map(|v| v as u32)
                .ok_or("invalid dimensions")
        };
        let width = dimension("width")?;
        let height = dimension("height")?;
        let size = u64::from(scanout_pitch(width)) * u64::from(height);
        let device = &ctx.device;
        if size > u64::from(device.limits().max_storage_buffer_binding_size) {
            return Err("frame exceeds device limit".into());
        }
        let pixels = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ObservePipe pixels"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ObservePipe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scanout"),
            layout: None,
            module: &module,
            entry_point: Some("scanout"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(e.to_string());
        }
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: pixels.as_entire_binding(),
            }],
        });
        Ok(Self {
            ctx,
            width,
            height,
            pixels,
            pipeline,
            bindings,
        })
    }

    pub fn render(&self, target: Option<&wgpu::Texture>) -> Result<(), String> {
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        if let Some(t) = target {
            if t.width() != self.width
                || t.height() != self.height
                || t.depth_or_array_layers() != 1
                || !matches!(
                    t.format(),
                    wgpu::TextureFormat::Rgba8Uint
                        | wgpu::TextureFormat::Rgba8Unorm
                        | wgpu::TextureFormat::Rgba8UnormSrgb
                )
                || !t.usage().contains(wgpu::TextureUsages::COPY_DST)
                || t.sample_count() != 1
            {
                return Err("expected a matching RGBA8 copy destination".into());
            }
            copy_pixels(&mut encoder, &self.pixels, t);
        }
        self.ctx.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Read back tightly packed RGB for comparison with evalObservePipe.
    pub fn read_rgb(&self) -> Result<Vec<u8>, String> {
        let bytes = read_gpu_buffer(
            &self.ctx.device,
            &self.ctx.queue,
            &self.pixels,
            self.pixels.size(),
        )
        .map_err(|e| e.to_string())?;
        let mut rgb = Vec::with_capacity((self.width * self.height * 3) as usize);
        for row in bytes.chunks_exact(scanout_pitch(self.width) as usize) {
            for pixel in row.chunks_exact(4).take(self.width as usize) {
                if pixel[3] != 255 {
                    return Err("incomplete pixel".into());
                }
                rgb.extend_from_slice(&pixel[..3]);
            }
        }
        Ok(rgb)
    }
}
