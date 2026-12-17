//! Checked standard MindTrainer cursor through the ordinary cartridge path.
use std::path::Path;
use wrela_cli::dialogue_cmd::CompiledWrelaCartridge;
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::WrelaInstance;
use wrela_tune::oracle::OracleClient;

fn fixture() -> CompiledWrelaCartridge {
    let client = OracleClient::discover(None).expect("wrela-oracle");
    let mut worker = client.spawn_worker().expect("start worker");
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/bench_v2/ClockTape.Wrela");
    CompiledWrelaCartridge::compile_path(&mut worker, &path).expect("emit real clock consumer")
}

fn step(
    vm: &mut WrelaInstance,
    gpu: Option<&mut WrelaGpuSession>,
    value: i32,
    sample: i32,
    reset: i32,
) {
    for (c, v) in [("in_value", value), ("in_sample", sample), ("in_reset", reset)] {
        assert!(vm.push_channel(c, &v.to_le_bytes()).unwrap());
    }
    if let Some(gpu) = gpu {
        gpu.write_frame(vm.state(), vm.input(), vm.output()).unwrap();
        vm.step_v2(100_000_000).unwrap();
        gpu.run(1);
        assert_eq!(gpu.read_state().unwrap().as_slice(), vm.state(), "0-LSB tape state");
    } else {
        vm.step_v2(100_000_000).unwrap();
    }
}

fn field(vm: &WrelaInstance, name: &str) -> i32 {
    vm.read_field::<i32>(name, 0).unwrap()
}

fn cursors(vm: &WrelaInstance) -> [[i32; 4]; 3] {
    ["cursor4", "cursor16", "cursor64"].map(|name| {
        vm.read_field::<[i32; 8]>(name, 0).unwrap()[..4].try_into().unwrap()
    })
}

fn holds(vm: &WrelaInstance) -> [i32; 4] {
    ["hold4_before", "hold16_before", "hold64_before", "ready64_before"]
        .map(|name| field(vm, name))
}

fn replay_control(compiled: &CompiledWrelaCartridge, mut gpu: Option<WrelaGpuSession>) {
    let mut full = compiled.spawn_vm().unwrap();
    for t in 1..=63 {
        step(&mut full, gpu.as_mut(), 4 * t, 1, 0);
        if t == 4 {
            assert_eq!((cursors(&full)[0][2], holds(&full)[0]), (10, 0));
        }
        if t == 5 {
            assert_eq!(holds(&full)[0], 10);
        }
        if t == 16 {
            assert_eq!((cursors(&full)[1][2], holds(&full)[1]), (34, 0));
        }
        if t == 17 {
            assert_eq!(holds(&full)[1], 34);
        }
    }
    assert_eq!(cursors(&full).map(|cursor| cursor[0]), [3, 3, 3]);
    assert_eq!(cursors(&full)[2][3], 0, "no fabricated tail commit");

    let mut resumed = compiled.spawn_vm().unwrap();
    resumed.state_mut().copy_from_slice(full.state());
    resumed.input_mut().copy_from_slice(full.input());
    resumed.output_mut().copy_from_slice(full.output());
    let mut other_future = compiled.spawn_vm().unwrap();
    other_future.state_mut().copy_from_slice(full.state());
    other_future.input_mut().copy_from_slice(full.input());
    other_future.output_mut().copy_from_slice(full.output());
    let ragged = cursors(&resumed);
    for _ in 0..9 {
        step(&mut resumed, gpu.as_mut(), i32::MAX, 0, 0);
        assert_eq!(cursors(&resumed), ragged, "padding advanced clock");
    }
    step(&mut full, gpu.as_mut(), 256, 1, 0);
    step(&mut resumed, gpu.as_mut(), 256, 1, 0);
    step(&mut other_future, gpu.as_mut(), 512, 1, 0);
    assert_eq!(cursors(&full), cursors(&resumed));
    assert_eq!(holds(&full), holds(&resumed));
    assert_eq!(holds(&full)[2..], [0, 0], "new hold must not be visible on commit tick");
    assert_eq!(holds(&other_future)[2..], holds(&full)[2..]);
    assert_eq!(cursors(&full)[2], [0, 0, 130, 1]);
    assert_eq!(cursors(&other_future)[2], [0, 0, 134, 1]);
    step(&mut full, gpu.as_mut(), 260, 1, 0);
    step(&mut resumed, gpu.as_mut(), 260, 1, 0);
    step(&mut other_future, gpu.as_mut(), 260, 1, 0);
    assert_eq!(cursors(&full), cursors(&resumed));
    assert_eq!(holds(&full), holds(&resumed));
    assert_eq!(holds(&full)[2..], [130, 1]);
    assert_eq!(holds(&other_future)[2..], [134, 1]);

    let before_bad = cursors(&full);
    step(&mut full, gpu.as_mut(), 16_385, 1, 1);
    assert_eq!(field(&full, "frame_accepted"), 0);
    assert_eq!(cursors(&full), before_bad, "rejected input must not clear a clock");
    step(&mut full, gpu.as_mut(), i32::MAX, 0, 1);
    assert_eq!(cursors(&full), [[0; 4]; 3], "clear-only must reach all clocks");
    let mut cold = compiled.spawn_vm().unwrap();
    step(&mut full, gpu.as_mut(), 3, 1, 0);
    step(&mut cold, gpu.as_mut(), 3, 1, 0);
    assert_eq!(cursors(&full), cursors(&cold));
    assert_eq!(holds(&full), holds(&cold));
    let phase_off = compiled.abi_json["columns"].as_array().unwrap().iter()
        .find(|c| c["name"] == "field.cursor4").unwrap()["off"].as_u64().unwrap() as usize;
    cold.state_mut()[phase_off..phase_off + 4].copy_from_slice(&4_i32.to_le_bytes());
    let corrupt = cursors(&cold);
    step(&mut cold, gpu.as_mut(), 5, 1, 1);
    assert_eq!(field(&cold, "frame_accepted"), 0);
    assert_eq!(cursors(&cold), corrupt, "a reset must not silently heal an invalid serialized cursor");
    let mut signed = compiled.spawn_vm().unwrap();
    for v in [-7, 1, 1, 2] {
        step(&mut signed, gpu.as_mut(), v, 1, 0);
    }
    assert_eq!(cursors(&signed)[0], [0, 0, 0, 1], "Q12 mean truncates to zero");
}

#[test]
fn clock_tape_wasmtime_ragged_partition_and_causality() {
    replay_control(&fixture(), None);
}

#[test]
fn clock_tape_real_device_matches_wasmtime() {
    let compiled = fixture();
    let ctx = GpuContext::acquire().expect("GPU hardware required for this test");
    let gpu = compiled.spawn_gpu(&ctx).expect("compiled GPU tape");
    replay_control(&compiled, Some(gpu));
}
