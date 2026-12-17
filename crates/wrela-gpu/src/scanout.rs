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
    camera: Option<ViewCamera>,
    snapshot: Option<wgpu::Buffer>,
    snapshot_bound: bool,
}

const LEGACY_EYE: u32 = 8192;
const MAX_HORIZONTAL_EYE: u32 = 32767;
const VIEW_EYE_MARKER: &str = "// wrela-checked-view-eye ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ViewEyeLimit(u32);

impl ViewEyeLimit {
    /// This receives the same bytes whose artifact hash and WGSL were
    /// checked on entry. Metadata alone cannot opt a legacy shader in.
    fn from_emitted(info: &Value, source: &str) -> Result<Self, String> {
        let horizontal = info["eyeLimit"]
            .as_u64()
            .filter(|n| (u64::from(LEGACY_EYE)..=u64::from(MAX_HORIZONTAL_EYE)).contains(n))
            .ok_or("invalid horizontal scanout eye limit")? as u32;
        let vertical = info.get("eyeVerticalLimit");
        let marked = |line: &&str| line.trim_start().starts_with(VIEW_EYE_MARKER.trim_end());
        let mut markers = source.split('\n').filter(marked);
        let marker = markers.next();
        if markers.next().is_some()
            || (vertical.is_some() && vertical.and_then(Value::as_u64) != Some(u64::from(LEGACY_EYE)))
        {
            return Err("invalid vertical or repeated scanout eye limit".into());
        }
        if horizontal == LEGACY_EYE && marker.is_none() {
            return Ok(Self(LEGACY_EYE));
        }
        let expected = format!("{VIEW_EYE_MARKER}xz={horizontal} y={LEGACY_EYE}");
        if horizontal == LEGACY_EYE
            || vertical.and_then(Value::as_u64) != Some(u64::from(LEGACY_EYE))
            || info["viewUniform"] != true
            || info["authoredFilm"] != true
            || info["filmPlanChecked"] != true
            || !info["filmEntry"].as_str().is_some_and(|s| !s.is_empty())
            || marker != Some(expected.as_str())
        {
            return Err("scanout eye envelope is not bound to a checked view shader".into());
        }
        Ok(Self(horizontal))
    }
}

struct ViewCamera {
    buffer: wgpu::Buffer,
    limit: ViewEyeLimit,
}

// MultiPass retains its original uniform envelope.
fn camera_bytes(words: [i32; 8]) -> Result<[u8; 32], String> {
    view_camera_bytes(words, ViewEyeLimit(LEGACY_EYE))
}

fn view_camera_bytes(words: [i32; 8], limit: ViewEyeLimit) -> Result<[u8; 32], String> {
    if words[3] != 0
        || words[0].unsigned_abs() > limit.0
        || words[1].unsigned_abs() > LEGACY_EYE
        || words[2].unsigned_abs() > limit.0
    {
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

#[cfg(test)]
mod view_eye_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn widened_uniform_needs_exact_emitted_pair_and_authored_admission() {
        let legacy = json!({"eyeLimit":8192});
        assert_eq!(ViewEyeLimit::from_emitted(&legacy, ""), Ok(ViewEyeLimit(8192)));
        assert!(ViewEyeLimit::from_emitted(&json!({"eyeLimit":8192,"eyeVerticalLimit":null}), "").is_err());
        let info = json!({"eyeLimit":30304,"eyeVerticalLimit":8192,"viewUniform":true,
            "authoredFilm":true,"filmPlanChecked":true,"filmEntry":"gallery_pixel"});
        let marker = "// wrela-checked-view-eye xz=30304 y=8192";
        let shader = format!("fn scene() {{}}\n{marker}\n");
        assert_eq!(ViewEyeLimit::from_emitted(&info, &shader), Ok(ViewEyeLimit(30304)));
        assert!(ViewEyeLimit::from_emitted(&info, "fn scene() {}").is_err());
        assert!(ViewEyeLimit::from_emitted(&info, "// wrela-checked-view-eye xz=30000 y=8192").is_err());
        assert!(ViewEyeLimit::from_emitted(&info, &format!("{shader}{marker}\n")).is_err());
        assert!(ViewEyeLimit::from_emitted(&legacy, &shader).is_err());
        let mut missing = info.clone();
        missing.as_object_mut().unwrap().remove("eyeVerticalLimit");
        assert!(ViewEyeLimit::from_emitted(&missing, &shader).is_err());
        for (name, value) in [
            ("eyeLimit", json!(32768)),
            ("eyeVerticalLimit", json!(8193)),
            ("viewUniform", json!(false)),
            ("authoredFilm", json!(false)),
            ("filmPlanChecked", json!(false)),
        ] {
            let mut malformed = info.clone();
            malformed[name] = value;
            assert!(ViewEyeLimit::from_emitted(&malformed, &shader).is_err(), "{name}");
        }
    }

    #[test]
    fn regular_and_legacy_packing_agree_on_shared_eyes_and_keep_vertical_cap() {
        let legacy = [8185, 850, -2310, 0, 73, 0, 0, 1021];
        let actual = [8226, 862, -2310, 0, 73, 0, 0, 1021];
        let wide = ViewEyeLimit(30304);
        assert_eq!(view_camera_bytes(legacy, wide), camera_bytes(legacy));
        assert!(view_camera_bytes(legacy, wide).is_ok());
        assert!(camera_bytes(actual).is_err(), "legacy/multi-pass scope widened");
        assert!(view_camera_bytes(actual, wide).is_ok());
        assert!(view_camera_bytes([30304, -8192, -30304, 0, 0, 0, 0, 1024], wide).is_ok());
        for bad in [
            [30305, 0, 0, 0, 0, 0, 0, 1024],
            [0, 0, -30305, 0, 0, 0, 0, 1024],
            [8226, 8193, 0, 0, 0, 0, 0, 1024],
            [8226, -8193, 0, 0, 0, 0, 0, 1024],
            [8226, 0, 0, 1, 0, 0, 0, 1024],
            [8226, 0, 0, 0, i32::MIN, 0, 0, 1],
        ] {
            assert!(view_camera_bytes(bad, wide).is_err(), "{bad:?}");
        }
    }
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
                || info["rotorLimit"] != 2_097_152
            {
                return Err("invalid view geometry".into());
            }
            let limit = ViewEyeLimit::from_emitted(info, source)?;
            let words =
                serde_json::from_value(info["camera"].clone()).map_err(|e| e.to_string())?;
            let initial = view_camera_bytes(words, limit)?;
            let b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ObservePipe eye and rotor"),
                size: 32,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&b, 0, &initial);
            Some(ViewCamera { buffer: b, limit })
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
        if let Some(input) = camera.as_ref().map(|c| &c.buffer).or(coefficients.as_ref()) {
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
        let camera = self.camera.as_ref().ok_or("scanout has a fixed camera")?;
        let [x, y, z] = eye;
        let [a, b, c, d] = rotor;
        let data = view_camera_bytes([x, y, z, 0, a, b, c, d], camera.limit)?;
        self.ctx.queue.write_buffer(&camera.buffer, 0, &data);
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

/// Multi-pass read-only observation pipeline (`gbuf_main` -> N ping-pong à-trous
/// `denoise_main` passes -> `tonemap_main`) with zero intermediate CPU readbacks.
/// Large frames (`w * h >= 500_000`) split `gbuf_main` into horizontal strips
/// with separate queue submits + `device.poll(Wait)` to prevent integrated-GPU
/// TDR timeouts (e.g. Linux AMDGPU/RADV ring timeout) without altering any pixel.
pub struct MultiPassScanout {
    ctx: GpuContext,
    width: u32,
    height: u32,
    pixels: wgpu::Buffer,
    _gbuf_a: wgpu::Buffer,
    _gbuf_b: wgpu::Buffer,
    _pass_cfgs: Vec<wgpu::Buffer>,
    _ext_bvh: Option<wgpu::Buffer>,
    _ext_tex: Option<wgpu::Buffer>,
    camera: Option<wgpu::Buffer>,
    snapshot: Option<wgpu::Buffer>,
    snapshot_bound: bool,
    gbuf_pipeline: wgpu::ComputePipeline,
    denoise_pipeline: wgpu::ComputePipeline,
    tonemap_pipeline: wgpu::ComputePipeline,
    gbuf_strips: Vec<(wgpu::BindGroup, u32)>,
    denoise_bgs: Vec<wgpu::BindGroup>,
    tonemap_bg: wgpu::BindGroup,
}

fn storage_bgl_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_bgl_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl MultiPassScanout {
    pub fn new(ctx: GpuContext, shader: &[u8], info: &Value) -> Result<Self, String> {
        Self::new_with_ext(ctx, shader, info, None, None)
    }

    pub fn new_with_ext(
        ctx: GpuContext,
        shader: &[u8],
        info: &Value,
        ext_bvh: Option<&[u8]>,
        ext_tex: Option<&[u8]>,
    ) -> Result<Self, String> {
        if info["multiPass"] != true || info["scanoutCert"] != true || info["deltaLsb"] != 0 {
            return Err("invalid multi-pass scanout certificate".into());
        }
        if info["artifactHash"].as_u64() != Some(wrela_abi::fingerprint(shader)) {
            return Err("invalid multi-pass scanout artifact hash".into());
        }
        let source = std::str::from_utf8(shader).map_err(|e| e.to_string())?;
        validate_wgsl_zero_float(source).map_err(|e| e.to_string())?;
        let dimension = |key: &str| {
            info[key]
                .as_u64()
                .filter(|v| (1..=8192).contains(v))
                .map(|v| v as u32)
                .ok_or("invalid multi-pass dimensions")
        };
        let width = dimension("width")?;
        let height = dimension("height")?;
        if info["format"].as_str() != Some("rgba8") {
            return Err("multi-pass scanout requires rgba8 format".into());
        }
        let strides: Vec<u32> = info["denoiseStrides"]
            .as_array()
            .ok_or("missing denoiseStrides")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .filter(|&s| (1..=64).contains(&s))
                    .map(|s| s as u32)
                    .ok_or("invalid denoise stride")
            })
            .collect::<Result<_, _>>()?;
        if strides.is_empty() || info["denoisePasses"].as_u64() != Some(strides.len() as u64) {
            return Err("mismatched denoisePasses and denoiseStrides".into());
        }
        let device = &ctx.device;
        let max_bind = u64::from(device.limits().max_storage_buffer_binding_size);
        let pitch = scanout_pitch(width);
        let pixel_size = u64::from(pitch) * u64::from(height);
        let gbuf_size = u64::from(width) * u64::from(height) * 32;
        if pixel_size > max_bind || gbuf_size > max_bind {
            return Err("multi-pass buffers exceed device storage binding limit".into());
        }
        let state_size = info["filmStateBytes"].as_u64().unwrap_or(0);
        if state_size != 0
            && (state_size % 65536 != 0
                || state_size > max_bind
                || info["authoredFilm"] != true
                || info["filmPlanChecked"] != true
                || info["filmStateHash"].as_u64().is_none())
        {
            return Err("invalid multi-pass observation snapshot binding".into());
        }

        let pixels = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MultiPass pixels"),
            size: pixel_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let gbuf_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MultiPass gbuf_a"),
            size: gbuf_size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let gbuf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MultiPass gbuf_b"),
            size: gbuf_size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let camera = if info["viewUniform"] == true {
            if width < height
                || (width - height) % 2 != 0
                || info["filmHeight"] != width
                || info["eyeLimit"] != 8192
                || info["rotorLimit"] != 2_097_152
            {
                return Err("invalid multi-pass view geometry".into());
            }
            let words =
                serde_json::from_value(info["camera"].clone()).map_err(|e| e.to_string())?;
            let initial = camera_bytes(words)?;
            let b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("MultiPass camera"),
                size: 32,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&b, 0, &initial);
            Some(b)
        } else {
            None
        };

        let snapshot = (state_size > 0).then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("MultiPass read-only state snapshot"),
                size: state_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let uses_ext_bvh = info["usesExtBvh"] == true;
        let uses_ext_tex = info["usesExtTex"] == true;
        let upload_ro_ext = |label: &str, data: Option<&[u8]>| -> Result<wgpu::Buffer, String> {
            let bytes = data.unwrap_or(&[]);
            if bytes.len() % 4 != 0 {
                return Err(format!("{label} length must be a multiple of 4 bytes"));
            }
            let effective: &[u8] = if bytes.is_empty() { &[0u8; 4] } else { bytes };
            let sz = effective.len() as u64;
            if sz > max_bind {
                return Err(format!("{label} exceeds device storage binding limit"));
            }
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: sz,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&buf, 0, effective);
            Ok(buf)
        };
        let ext_bvh_buf = if uses_ext_bvh {
            Some(upload_ro_ext("MultiPass read-only ext_bvh", ext_bvh)?)
        } else {
            None
        };
        let ext_tex_buf = if uses_ext_tex {
            Some(upload_ro_ext("MultiPass read-only ext_tex", ext_tex)?)
        } else {
            None
        };

        // Explicit bind group layouts guarantee exact binding contracts even if a
        // pass omits optional references to `seg_state` or `gbuf_in`.
        let mut gbuf_bgl_entries = Vec::new();
        if camera.is_some() {
            gbuf_bgl_entries.push(uniform_bgl_entry(1));
        }
        if snapshot.is_some() {
            gbuf_bgl_entries.push(storage_bgl_entry(2, true));
        }
        gbuf_bgl_entries.push(storage_bgl_entry(4, false));
        gbuf_bgl_entries.push(uniform_bgl_entry(5));
        if ext_bvh_buf.is_some() {
            gbuf_bgl_entries.push(storage_bgl_entry(6, true));
        }
        if ext_tex_buf.is_some() {
            gbuf_bgl_entries.push(storage_bgl_entry(7, true));
        }

        let gbuf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MultiPass gbuf bgl"),
            entries: &gbuf_bgl_entries,
        });
        let denoise_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MultiPass denoise bgl"),
            entries: &[
                storage_bgl_entry(3, true),
                storage_bgl_entry(4, false),
                uniform_bgl_entry(5),
            ],
        });
        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MultiPass tonemap bgl"),
            entries: &[
                storage_bgl_entry(0, false),
                storage_bgl_entry(3, true),
                uniform_bgl_entry(5),
            ],
        });

        let gbuf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MultiPass gbuf pl"),
            bind_group_layouts: &[&gbuf_bgl],
            push_constant_ranges: &[],
        });
        let denoise_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MultiPass denoise pl"),
            bind_group_layouts: &[&denoise_bgl],
            push_constant_ranges: &[],
        });
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MultiPass tonemap pl"),
            bind_group_layouts: &[&tonemap_bgl],
            push_constant_ranges: &[],
        });

        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MultiPassFilm"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let gbuf_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gbuf_main"),
            layout: Some(&gbuf_pl),
            module: &module,
            entry_point: Some("gbuf_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let denoise_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("denoise_main"),
            layout: Some(&denoise_pl),
            module: &module,
            entry_point: Some("denoise_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let tonemap_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tonemap_main"),
            layout: Some(&tonemap_pl),
            module: &module,
            entry_point: Some("tonemap_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(e.to_string());
        }

        let make_cfg = |label: &str, words: [u32; 4]| -> wgpu::Buffer {
            let b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut raw = [0u8; 16];
            for (dst, w) in raw.chunks_exact_mut(4).zip(words) {
                dst.copy_from_slice(&w.to_le_bytes());
            }
            ctx.queue.write_buffer(&b, 0, &raw);
            b
        };

        // Split heavy large-frame primary G-buffer dispatches into 8 horizontal strips
        // so integrated GPUs (e.g., AMD RADV Renoir) stay well below OS TDR limits.
        let num_strips: u32 = if u64::from(width) * u64::from(height) >= 500_000 {
            8.min(height)
        } else {
            1
        };
        let strip_rows = height.div_ceil(num_strips);
        let mut strip_ranges = Vec::new();
        let mut y0 = 0u32;
        while y0 < height {
            let y1 = (y0 + strip_rows).min(height);
            strip_ranges.push((y0, y1));
            y0 = y1;
        }

        let mut pass_cfgs = Vec::with_capacity(strip_ranges.len() + strides.len() + 1);
        for &(sy0, sy1) in &strip_ranges {
            pass_cfgs.push(make_cfg(
                "MultiPass gbuf strip pass_cfg",
                [sy0, sy1, width, height],
            ));
        }
        let denoise_cfg_base = strip_ranges.len();
        for (i, &stride) in strides.iter().enumerate() {
            pass_cfgs.push(make_cfg(
                "MultiPass denoise pass_cfg",
                [i as u32, stride, width, height],
            ));
        }
        let tonemap_cfg_idx = pass_cfgs.len();
        pass_cfgs.push(make_cfg("MultiPass tonemap pass_cfg", [0, 0, width, height]));

        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut gbuf_strips = Vec::with_capacity(strip_ranges.len());
        for (s_idx, &(sy0, sy1)) in strip_ranges.iter().enumerate() {
            let mut entries = Vec::with_capacity(6);
            if let Some(cam) = camera.as_ref() {
                entries.push(wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cam.as_entire_binding(),
                });
            }
            if let Some(snap) = snapshot.as_ref() {
                entries.push(wgpu::BindGroupEntry {
                    binding: 2,
                    resource: snap.as_entire_binding(),
                });
            }
            entries.push(wgpu::BindGroupEntry {
                binding: 4,
                resource: gbuf_a.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 5,
                resource: pass_cfgs[s_idx].as_entire_binding(),
            });
            if let Some(eb) = ext_bvh_buf.as_ref() {
                entries.push(wgpu::BindGroupEntry {
                    binding: 6,
                    resource: eb.as_entire_binding(),
                });
            }
            if let Some(et) = ext_tex_buf.as_ref() {
                entries.push(wgpu::BindGroupEntry {
                    binding: 7,
                    resource: et.as_entire_binding(),
                });
            }
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("MultiPass gbuf strip bg"),
                layout: &gbuf_bgl,
                entries: &entries,
            });
            gbuf_strips.push((bg, (sy1 - sy0).div_ceil(8)));
        }
        let mut denoise_bgs = Vec::with_capacity(strides.len());
        for i in 0..strides.len() {
            let (src, dst) = if i % 2 == 0 {
                (&gbuf_a, &gbuf_b)
            } else {
                (&gbuf_b, &gbuf_a)
            };
            denoise_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("MultiPass denoise bg"),
                layout: &denoise_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: pass_cfgs[denoise_cfg_base + i].as_entire_binding(),
                    },
                ],
            }));
        }
        let final_gbuf = if strides.len() % 2 == 0 {
            &gbuf_a
        } else {
            &gbuf_b
        };
        let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MultiPass tonemap bg"),
            layout: &tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pixels.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: final_gbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: pass_cfgs[tonemap_cfg_idx].as_entire_binding(),
                },
            ],
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(e.to_string());
        }

        Ok(Self {
            ctx,
            width,
            height,
            pixels,
            _gbuf_a: gbuf_a,
            _gbuf_b: gbuf_b,
            _pass_cfgs: pass_cfgs,
            _ext_bvh: ext_bvh_buf,
            _ext_tex: ext_tex_buf,
            camera,
            snapshot,
            snapshot_bound: state_size == 0,
            gbuf_pipeline,
            denoise_pipeline,
            tonemap_pipeline,
            gbuf_strips,
            denoise_bgs,
            tonemap_bg,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn gbuf_strip_count(&self) -> usize {
        self.gbuf_strips.len()
    }

    pub fn set_snapshot(&mut self, state: &[u8]) -> Result<(), String> {
        let buffer = self
            .snapshot
            .as_ref()
            .ok_or("multi-pass scanout has no state binding")?;
        self.snapshot_bound = false;
        if buffer.size() != state.len() as u64 {
            return Err("multi-pass snapshot length mismatch".into());
        }
        self.ctx.queue.write_buffer(buffer, 0, state);
        self.snapshot_bound = true;
        Ok(())
    }

    pub fn set_eye(&self, eye: [i32; 3], rotor: [i32; 4]) -> Result<(), String> {
        let buffer = self
            .camera
            .as_ref()
            .ok_or("multi-pass scanout has a fixed camera")?;
        let [x, y, z] = eye;
        let [a, b, c, d] = rotor;
        let data = camera_bytes([x, y, z, 0, a, b, c, d])?;
        self.ctx.queue.write_buffer(buffer, 0, &data);
        Ok(())
    }

    /// Execute Pass 0 (`gbuf_main`, row-striped on large frames `>= 500_000` px
    /// to prevent integrated-GPU TDR) + N ping-pong à-trous `denoise_main` passes
    /// + `tonemap_main` (+ optional texture copy) with ZERO intermediate CPU readbacks.
    pub fn render(&self, target: Option<&wgpu::Texture>) -> Result<(), String> {
        if !self.snapshot_bound {
            return Err("multi-pass observation requires a committed state snapshot".into());
        }
        let gx = self.width.div_ceil(8);
        let gy = self.height.div_ceil(8);
        if self.gbuf_strips.len() > 1 {
            for (strip_bg, strip_gy) in &self.gbuf_strips {
                let mut enc = self.ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.gbuf_pipeline);
                    pass.set_bind_group(0, strip_bg, &[]);
                    pass.dispatch_workgroups(gx, *strip_gy, 1);
                }
                self.ctx.queue.submit(Some(enc.finish()));
                let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
            }
        }
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        if self.gbuf_strips.len() == 1 {
            let (strip_bg, strip_gy) = &self.gbuf_strips[0];
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.gbuf_pipeline);
            pass.set_bind_group(0, strip_bg, &[]);
            pass.dispatch_workgroups(gx, *strip_gy, 1);
        }
        for bg in &self.denoise_bgs {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.denoise_pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, &self.tonemap_bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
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
                    return Err("incomplete multi-pass pixel".into());
                }
                rgb.extend_from_slice(&pixel[..3]);
            }
        }
        Ok(rgb)
    }
}
