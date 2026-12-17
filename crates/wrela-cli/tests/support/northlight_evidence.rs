//! CPU-only checks for the Phase 45 fixture. These do not qualify a render.

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Observation {
    pub tick: i32,
    pub cells: [(i32, i32); 3],
    pub felled_bits: i32,
    pub kiln_temp_k: i32,
    pub kiln_coke: i32,
    pub scroll_word: i32,
    pub weir_level: i32,
    pub upstream: i32,
}

/// The two histories may differ in other world fields (for example paid
/// energy). Require all *observed* fields except the river pair to agree.
pub fn check_pair(built: Observation, control: Observation) {
    assert_eq!(control.weir_level, 0, "no-build replay built a weir");
    assert!(built.weir_level >= 2, "expected two weir actions to succeed");
    assert!(control.upstream >= 0 && built.upstream > control.upstream,
        "expected a higher committed upstream pool: {built:?} vs {control:?}");
    assert_eq!(
        Observation {
            weir_level: control.weir_level,
            upstream: control.upstream,
            ..built
        },
        control,
        "non-river observations must match at the same tick"
    );
}

/// Fixture display scale, not a physical depth calibration. Both snapshots
/// use the same datum. A zero delta must never inherit the minimum rise.
pub fn rise_q8(upstream: i32, datum: i32) -> i32 {
    assert!(datum >= 0 && upstream >= datum);
    if upstream == datum {
        0
    } else {
        ((upstream - datum) / 2).clamp(24, 68)
    }
}

/// Keep in sync with scripts/v2_matrix.py:is_physical_gpu_adapter.
pub fn hardware_adapter(backend: &str, device_type: &str, name: &str) -> bool {
    let name = name.trim().to_ascii_lowercase();
    matches!(backend, "Metal" | "Vulkan" | "Dx12")
        && matches!(device_type, "IntegratedGpu" | "DiscreteGpu")
        && !name.is_empty()
        && !["llvmpipe", "swiftshader", "lavapipe", "software", "microsoft basic render"]
            .iter()
            .any(|marker| name.contains(*marker))
}

pub fn check_rgb(label: &str, w: usize, h: usize, gpu: &[u8], wasm: &[u8]) {
    assert!(w > 0 && h > 0);
    let bytes = w.checked_mul(h).and_then(|n| n.checked_mul(3)).expect("RGB size");
    assert_eq!(gpu.len(), bytes, "{label}: unexpected GPU RGB length");
    assert_eq!(wasm.len(), bytes, "{label}: unexpected Wasmtime RGB length");
    if let Some(i) = gpu.iter().zip(wasm).position(|(a, b)| a != b) {
        panic!("{label}: GPU vs Wasmtime mismatch at ({}, {}) channel {}: {} != {}",
            i / 3 % w, i / 3 / w, i % 3, gpu[i], wasm[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTROL: Observation = Observation {
        tick: 12,
        cells: [(2, 3), (3, 4), (4, 4)],
        felled_bits: 1,
        kiln_temp_k: 1200,
        kiln_coke: 1,
        scroll_word: 0x5A3C,
        weir_level: 0,
        upstream: 40,
    };
    const BUILT: Observation = Observation { weir_level: 2, upstream: 120, ..CONTROL };

    #[test]
    fn matched_replay_uses_one_datum() {
        check_pair(BUILT, CONTROL);
        assert_eq!(rise_q8(CONTROL.upstream, CONTROL.upstream), 0);
        assert_eq!(rise_q8(BUILT.upstream, CONTROL.upstream), 40);
        assert_eq!(rise_q8(41, 40), 24);
        assert_eq!(rise_q8(300, 40), 68);
    }

    #[test]
    fn reject_confounded_or_vacuous_replays() {
        for bad in [
            Observation { tick: 11, ..CONTROL },
            Observation { weir_level: 1, ..CONTROL },
            Observation { kiln_temp_k: 290, ..CONTROL },
            Observation { upstream: BUILT.upstream, ..CONTROL },
            Observation { upstream: BUILT.upstream + 1, ..CONTROL },
        ] {
            assert!(std::panic::catch_unwind(|| check_pair(BUILT, bad)).is_err());
        }
    }

    #[test]
    fn reject_unqualified_adapters() {
        assert!(hardware_adapter("Metal", "IntegratedGpu", "Apple M4"));
        assert!(hardware_adapter("Vulkan", "DiscreteGpu", "GPU 1"));
        assert!(!hardware_adapter("Vulkan", "Cpu", "GPU 1"));
        assert!(!hardware_adapter("Gl", "DiscreteGpu", "GPU 1"));
        for name in [" ", "llvmpipe (LLVM)", "SwiftShader", "Microsoft Basic Render Driver"] {
            assert!(!hardware_adapter("Vulkan", "IntegratedGpu", name));
        }
    }

    #[test]
    fn reject_prefixes_and_different_pixels() {
        let full = &[1, 2, 3, 4, 5, 6][..];
        check_rgb("match", 2, 1, full, full);
        for (a, b) in [
            (full, &full[..3]),
            (&full[..3], full),
            (&full[..3], &full[..3]),
            (full, &[1, 2, 3, 4, 5, 7][..]),
        ] {
            assert!(std::panic::catch_unwind(|| check_rgb("bad", 2, 1, a, b)).is_err());
        }
    }
}
