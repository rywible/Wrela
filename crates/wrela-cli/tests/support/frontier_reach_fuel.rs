//! Opt-in native metering of the same immutable qualification replay as the Lean smoke.
use std::io::{Cursor, Read, Write};
use std::process::{Command, Stdio};
use wrela_host::{HostError, MemoryLayout, ReturnVal, WrelaHost, WrelaInstance};

const STEP_FUEL: u64 = 32_000_000;
const MAX_FIXTURE_BYTES: u64 = 8 * 1024 * 1024;

fn take(reader: &mut Cursor<&[u8]>, n: usize) -> Vec<u8> {
    assert!(n <= reader.get_ref().len() - reader.position() as usize);
    let mut out = vec![0; n];
    reader.read_exact(&mut out).expect("truncated fuel fixture");
    out
}

fn word(reader: &mut Cursor<&[u8]>) -> usize {
    let mut b = [0; 4];
    reader.read_exact(&mut b).expect("truncated fixture header");
    u32::from_le_bytes(b) as usize
}

fn value(m: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(m[off..][..4].try_into().unwrap())
}

fn call(vm: &mut WrelaInstance, entering: &[u8], fuel: u64) -> Result<u64, HostError> {
    vm.restore_state_region(entering)?;
    let result = vm.call_args("step", &[ReturnVal::I32(value(entering, 0))], fuel)?;
    assert!(matches!(result.return_val, Some(ReturnVal::I32(0))));
    Ok(result.fuel_used)
}

#[test]
fn frontier_selected_reach_row_uses_less_native_fuel_at_equal_boundaries() {
    let mut child = Command::new("lake")
        .current_dir(super::repo_root().join("spec"))
        .args([
            "env",
            "lean",
            "-j1",
            "--run",
            "WrelaSubgoalReachSmoke.lean",
            "--native-fuel-fixture",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("start the checked Lean fixture (run lake build first)");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"selected-row-fuel-fixture/1\n")
        .unwrap();
    // Never place fixture images or compiler artifacts in logs or on disk.
    let mut stream = Vec::new();
    child
        .stdout
        .take()
        .unwrap()
        .take(MAX_FIXTURE_BYTES + 1)
        .read_to_end(&mut stream)
        .unwrap();
    let ok = child.wait().unwrap().success();
    assert!(ok && stream.len() as u64 <= MAX_FIXTURE_BYTES);

    let mut fixture = Cursor::new(stream.as_slice());
    let layout = MemoryLayout::from_header_bytes(&take(&mut fixture, 32)).unwrap();
    let ctrl = word(&mut fixture);
    let water = word(&mut fixture);
    let cases = word(&mut fixture);
    assert!(ctrl + 4 <= layout.state_bytes && water + 4 <= layout.state_bytes);
    assert_eq!(cases, 9, "expected eight checked inputs and one rain fork");

    let host = WrelaHost::with_layout(layout).unwrap();
    let mut instantiate = || {
        let size = word(&mut fixture);
        host.compile(&take(&mut fixture, size))
            .expect("compile the audited fixture with Wasmtime")
            .instantiate_with_layout(layout)
            .unwrap()
    };
    let mut incumbent = instantiate();
    let mut candidate = instantiate();
    let mut totals = [0, 0];
    let mut first_input = Vec::new();
    let mut first_water = 0;
    for boundary in 0..cases {
        let control = word(&mut fixture) as u32;
        let before = take(&mut fixture, layout.total_bytes());
        let after = take(&mut fixture, layout.total_bytes());
        let mut costs = [0; 2];
        for (arm, vm) in [&mut incumbent, &mut candidate].into_iter().enumerate() {
            costs[arm] = call(vm, &before, STEP_FUEL).expect("complete a metered native step");
            let observed = &vm.linear_memory()[..layout.total_bytes()];
            let actual = observed.iter().zip(&after).position(|(a, b)| a != b);
            assert!(
                actual.is_none(),
                "boundary {boundary}, arm {arm}, memory offset {actual:?}"
            );
            assert!(
                value(observed, ctrl) == control,
                "weather input did not commit"
            );
        }
        assert!(
            costs[1] <= costs[0] && costs[1] > 0,
            "native fuel worsened at boundary {boundary}: {costs:?}"
        );
        for arm in 0..2 {
            totals[arm] += costs[arm];
        }
        let native_water = value(incumbent.state(), water);
        if boundary == 0 {
            first_input = before;
            first_water = native_water;
            // On the exact same step, a shared cap must admit only the cheaper candidate.
            assert!(
                costs[1] < costs[0],
                "first boundary needs a discriminating fuel cap"
            );
            let cap = costs[1] + (costs[0] - costs[1]) / 2;
            assert_eq!(call(&mut candidate, &first_input, cap).unwrap(), costs[1]);
            assert!(&candidate.linear_memory()[..layout.total_bytes()] == after);
            assert!(matches!(
                call(&mut incumbent, &first_input, cap),
                Err(HostError::Trap { .. })
            ));
        } else if boundary == cases - 1 {
            let input = layout.input_offset()..layout.table_offset();
            assert!(before[..input.start] == first_input[..input.start]);
            assert!(before[input.end..] == first_input[input.end..]);
            assert!(before[input.clone()] != first_input[input]);
            assert!(
                native_water > first_water,
                "changing only rain must raise real public water"
            );
        }
    }
    assert_eq!(fixture.position(), stream.len() as u64);
    assert!(totals[1] < totals[0], "no native fuel improvement: {totals:?}");
    println!(
        "{cases} Wasmtime pairs, exact six-segment boundaries, total fuel {} -> {}; no rollout",
        totals[0], totals[1]
    );
}
