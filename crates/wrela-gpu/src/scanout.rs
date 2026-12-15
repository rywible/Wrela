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
    sensor: bool,
    pixels: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    camera: Option<wgpu::Buffer>,
    snapshot: Option<wgpu::Buffer>,
    snapshot_bound: bool,
}

fn camera_bytes(words: [i32; 8]) -> Result<[u8; 32], String> {
    if words[3] != 0 || words[..3].iter().any(|x| x.unsigned_abs() > 8192) {
        return Err("camera eye outside checked volume".into());
    }
    let norm: i128 = words[4..].iter().map(|&x| i128::from(x).pow(2)).sum();
    if !(1..=2_097_152).contains(&norm) {
        return Err("camera rotor outside checked range".into());
    }
    let mut bytes = [0; 32];
    for (dst, value) in bytes.chunks_exact_mut(4).zip(words) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

impl Scanout {
    pub fn new(ctx: GpuContext, shader: &[u8], info: &Value) -> Result<Self, String> {
        if info["scanoutCert"] != true || info["deltaLsb"] != 0 {
            return Err("invalid scanout certificate".into());
        }
        Self::create(ctx, shader, info, None)
    }

    /// Signed little-endian i16 pairs of predicted and observed octets.
    /// Shares the display decoder but has no camera or world binding.
    pub fn from_spectra(
        ctx: GpuContext,
        shader: &[u8],
        info: &Value,
        input: &[u8],
    ) -> Result<Self, String> {
        if info["stage"] != "lens"
            || info["format"] != "rgba8"
            || info["width"] != 16
            || info["height"]
                .as_u64()
                .filter(|n| (1..=8192).contains(n))
                .is_none()
            || input.len() as u64 != 32 * info["height"].as_u64().unwrap()
            || info["coefficientsHash"] != wrela_abi::fingerprint(input)
            || info["sharedBytes"] != 768
            || info["viewUniform"] == true
        {
            return Err("invalid optical spectrum or extent".into());
        }
        Self::create(ctx, shader, info, Some(input))
    }

    fn create(
        ctx: GpuContext,
        shader: &[u8],
        info: &Value,
        spectra: Option<&[u8]>,
    ) -> Result<Self, String> {
        if info["artifactHash"].as_u64() != Some(wrela_abi::fingerprint(shader)) {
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
        let sensor = match info["format"].as_str() {
            Some("rgba8") => false,
            Some("wht8-i32") if width % 8 == 0 && height % 8 == 0 => true,
            _ => return Err("invalid observation format or incomplete sensor tile".into()),
        };
        let pitch = if sensor {
            width * 4
        } else {
            scanout_pitch(width)
        };
        let size = u64::from(pitch) * u64::from(height);
        let device = &ctx.device;
        if size > u64::from(device.limits().max_storage_buffer_binding_size) {
            return Err("frame exceeds device limit".into());
        }
        let state_size = info["filmStateBytes"].as_u64().unwrap_or(0);
        if state_size != 0
            && (spectra.is_some()
                || state_size % 65536 != 0
                || state_size > u64::from(device.limits().max_storage_buffer_binding_size)
                || info["authoredFilm"] != true
                || info["filmPlanChecked"] != true
                || info["filmStateHash"].as_u64().is_none())
        {
            return Err("invalid observation snapshot binding".into());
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
            entry_point: Some(if sensor { "sensor_wht" } else { "scanout" }),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(e.to_string());
        }
        let camera = if info["viewUniform"] == true {
            if sensor
                || width < height
                || (width - height) % 2 != 0
                || info["filmHeight"] != width
                || info["eyeLimit"] != 8192
                || info["rotorLimit"] != 2_097_152
            {
                return Err("invalid view geometry".into());
            }
            let words =
                serde_json::from_value(info["camera"].clone()).map_err(|e| e.to_string())?;
            let initial = camera_bytes(words)?;
            let b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ObservePipe eye and rotor"),
                size: 32,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&b, 0, &initial);
            Some(b)
        } else {
            None
        };
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: pixels.as_entire_binding(),
        }];
        let coefficients = spectra.map(|bytes| {
            let words = bytes
                .chunks_exact(2)
                .flat_map(|pair| i32::from(i16::from_le_bytes([pair[0], pair[1]])).to_le_bytes())
                .collect::<Vec<_>>();
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Read-only optical spectrum"),
                size: words.len() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&buffer, 0, &words);
            buffer
        });
        if let Some(input) = camera.as_ref().or(coefficients.as_ref()) {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: input.as_entire_binding(),
            });
        }
        let snapshot = (state_size > 0).then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ObservePipe read-only state snapshot"),
                size: state_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        if let Some(input) = snapshot.as_ref() {
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: input.as_entire_binding(),
            });
        }
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(e.to_string());
        }
        Ok(Self {
            ctx,
            width,
            height,
            sensor,
            pixels,
            pipeline,
            bindings,
            camera,
            snapshot,
            snapshot_bound: state_size == 0,
        })
    }

    /// Bind one committed Wrela state. Reject failed replacements without
    /// leaving the last valid frame available under the new pose.
    pub fn set_snapshot(&mut self, state: &[u8]) -> Result<(), String> {
        let buffer = self
            .snapshot
            .as_ref()
            .ok_or("scanout has no state binding")?;
        self.snapshot_bound = false;
        if buffer.size() != state.len() as u64 {
            return Err("observation snapshot length mismatch".into());
        }
        self.ctx.queue.write_buffer(buffer, 0, state);
        self.snapshot_bound = true;
        Ok(())
    }

    /// Upload only the bounded pose. The shader and checked scene stay resident.
    pub fn set_eye(&self, eye: [i32; 3], rotor: [i32; 4]) -> Result<(), String> {
        let buffer = self.camera.as_ref().ok_or("scanout has a fixed camera")?;
        let [x, y, z] = eye;
        let [a, b, c, d] = rotor;
        let data = camera_bytes([x, y, z, 0, a, b, c, d])?;
        self.ctx.queue.write_buffer(buffer, 0, &data);
        Ok(())
    }

    pub fn render(&self, target: Option<&wgpu::Texture>) -> Result<(), String> {
        if !self.snapshot_bound {
            return Err("observation requires a committed state snapshot".into());
        }
        if self.sensor && target.is_some() {
            return Err("cannot present WHT coefficients as RGBA pixels".into());
        }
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

    fn read_buffer(&self) -> Result<Vec<u8>, String> {
        read_gpu_buffer(
            &self.ctx.device,
            &self.ctx.queue,
            &self.pixels,
            self.pixels.size(),
        )
        .map_err(|e| e.to_string())
    }

    /// Row-major signed H8 coefficients from the sensor dispatch itself.
    pub fn read_wht(&self) -> Result<Vec<i32>, String> {
        if !self.sensor {
            return Err("expected a sensor dispatch".into());
        }
        Ok(self
            .read_buffer()?
            .chunks_exact(4)
            .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
            .collect())
    }

    /// Read back tightly packed RGB for comparison with evalObservePipe.
    pub fn read_rgb(&self) -> Result<Vec<u8>, String> {
        if self.sensor {
            return Err("expected a display dispatch".into());
        }
        let bytes = self.read_buffer()?;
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
