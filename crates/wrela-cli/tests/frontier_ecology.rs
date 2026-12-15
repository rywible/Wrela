//! Population accounting in the development chart, outside the transfer basin.
//! The host only delivers a compiled cartridge and reads committed words.
//! This is a Wasmtime intervention, not independent seasonal validation.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const LABELS: [&str; 7] = ["moss", "grass", "fern", "sedge", "shrub", "alder", "fir"];
const MODEL: &str = include_str!("../../../cartridges/bench_v2/phase40_watershed.Wrela");
const SITES: usize = 64 * 64;
const GENE: u32 = (1 << 18) - 1;

fn instantiate(w: &mut OracleWorker, model: &str) -> WrelaInstance {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/bench_v2/phase40_watershed.Wrela");
    let program = w.link_file(&path, model.as_bytes()).unwrap();
    assert!(program.accepted, "{}", program.metadata);
    let wasm = w
        .request(Operation::Inspect, &program.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(w, &program.artifact).unwrap();
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&bytes);
    vm
}

fn columns(vm: &WrelaInstance) -> BTreeMap<String, usize> {
    let schema: serde_json::Value =
        serde_json::from_slice(vm.manifest().unwrap().canonical()).unwrap();
    schema["columns"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|col| {
            let name = col["name"].as_str()?.strip_prefix("field.")?;
            assert_eq!(col["ty"], "i32");
            assert_eq!(col["card"], SITES);
            assert_eq!(col["seg"], "state");
            Some((name.to_owned(), col["off"].as_u64().unwrap() as usize))
        })
        .collect()
}

fn word(memory: &[u8], offset: usize, i: usize) -> u32 {
    let addr = offset + i * 4;
    u32::from_le_bytes(memory[addr..addr + 4].try_into().unwrap())
}

#[derive(Default, Debug)]
struct Census {
    occupied: u64,
    dual: u64,
    established: BTreeSet<(usize, u32)>,
    carbon: u64,
    litter: u64,
    surface: u64,
    pollen_events: u64,
    donor_epochs: u64,
}

fn census(state: &[u8], cols: &BTreeMap<String, usize>) -> Census {
    let mut obs = Census::default();
    let mut paid = vec![0; SITES];
    for (family, key) in LABELS.iter().enumerate() {
        let comp = cols[*key];
        let l = cols[&format!("{key}_a")];
        let r = cols[&format!("{key}_b")];
        for (i, budget) in paid.iter_mut().enumerate() {
            let a = word(state, l, i);
            let b = word(state, r, i);
            assert_eq!(
                (a >> 24) + (b >> 24),
                word(state, comp, i),
                "cohort partition {key} {i}"
            );
            obs.dual += u64::from(a != 0 && b != 0);
            for q in [a, b] {
                if q == 0 {
                    continue;
                }
                let age = (q >> 18) & 63;
                let mass = q >> 24;
                assert!(age >= 1 && (1..=96).contains(&mass));
                *budget += mass;
                obs.occupied += 1;
                if age >= 5 && mass >= 3 {
                    obs.established.insert((family, q & GENE));
                }
            }
        }
    }
    let mut total_water = 0;
    let mut total_energy = 0i64;
    for (i, mass) in paid.into_iter().enumerate() {
        let n = |name: &str| word(state, cols[name], i);
        let bio = mass + n("litter");
        assert_eq!(bio, n("biomass"));
        assert_eq!(bio, n("bound"));
        assert_eq!(bio + 24, n("oxygen"));
        assert_eq!(bio + n("stock"), 96);
        assert_eq!(bio + n("nutrient"), 96);
        obs.carbon += u64::from(mass);
        obs.litter += u64::from(n("litter"));
        obs.surface += u64::from(n("water"));
        total_water += bio + n("pore") + n("water") + n("vapour") + n("ice");
        total_energy += i64::from(n("heat")) + 16 * i64::from(n("vapour"))
            - 4 * i64::from(n("ice"))
            + 8 * i64::from(bio);
    }
    assert_eq!(total_water, 320 * SITES as u32);
    assert_eq!(total_energy, 7520 * SITES as i64);
    obs
}

fn advance(vm: &mut WrelaInstance) -> Census {
    let layout = columns(vm);
    let mut arrivals = 0;
    let mut changed = 0;

    let mut last = vm.state().to_vec();
    let mut obs = None;
    for t in 1..=5057 {
        vm.step_v2(1_000_000_000).unwrap();
        if (t - 1) % 64 != 0 {
            continue;
        }
        let state = vm.state();
        let mut q = 0;
        for i in 0..SITES {
            let fertilized = word(state, layout["crossed"], i);
            assert!(fertilized <= 1);
            if fertilized == 1 {
                arrivals += 1;
                let family = word(state, layout["recruit"], i) as usize;
                assert!((1..=7).contains(&family));
                let form = LABELS[family - 1];
                let mut found = false;
                for slot in ["a", "b"] {
                    let offset = layout[&format!("{form}_{slot}")];
                    let after = word(state, offset, i);
                    if word(&last, offset, i) == 0 && after != 0 {
                        assert_eq!(after >> 24, 1);
                        assert_eq!(after >> 18 & 63, 1);
                        found = true;
                    }
                }
                assert!(found, "unfunded fertilization at {i}");
            }
            q += word(state, layout["pollen"], i).min(1);
        }
        if q > 0 {
            changed += 1;
        }
        if [1, 449, 1473, 5057].contains(&t) {
            obs = Some(census(state, &layout));
        }
        last.copy_from_slice(state);
    }
    let mut obs = obs.unwrap();
    obs.pollen_events = arrivals;
    obs.donor_epochs = changed;
    obs
}

#[test]
fn windborne_inheritance_changes_tissue_and_water() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut w = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let site = "let inbound=pollen[index_at(c,Hydro__upwind(to_i32(c),64))];";
    assert_eq!(MODEL.matches(site).count(), 1);
    let mut open = instantiate(&mut w, MODEL);
    let mut blocked = instantiate(&mut w, &MODEL.replace(site, "let inbound=0;"));
    let mut sham = instantiate(
        &mut w,
        &MODEL.replace(site, &site.replace("=pollen", "=0+pollen")),
    );
    assert_eq!(open.state(), blocked.state());
    assert_eq!(open.state(), sham.state());
    let original = advance(&mut open);
    let intervention = advance(&mut blocked);
    let unchanged = advance(&mut sham);
    assert!(open.state() == sham.state());
    assert!(original.donor_epochs > 0 && original.pollen_events > 0);
    assert!(intervention.donor_epochs > 0);
    assert_eq!(intervention.pollen_events, 0);
    assert_ne!(intervention.carbon, original.carbon);
    assert_ne!(intervention.surface, original.surface);
    assert_ne!(intervention.established, original.established);
    assert!(original.dual > 0);
    assert_eq!(original.established, unchanged.established);
    for (label, c) in [("open", original), ("blocked", intervention)] {
        eprintln!("{label} occupied={} dual={} established={} pollen={} donor_epochs={} live={} litter={} surface={}",
            c.occupied,c.dual,c.established.len(),c.pollen_events,c.donor_epochs,c.carbon,c.litter,c.surface);
    }
}
