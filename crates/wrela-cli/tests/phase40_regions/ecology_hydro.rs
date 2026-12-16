//! M9 Committed Physical Ecology, Water-Quality Optics & Unified Palubicki/Pipe-Model Bridge:
//!   1. Submerged-channel root-anoxia drowning & germination exclusion (zero trees in active
//!      submerged channels; 100% drowned wood conserved into `litter` + `drowned_snag`).
//!   2. Committed water-quality optics (`flow_speed`, `stagnation_ticks`, `suspended_sediment`,
//!      `dissolved_tannin`, `surface_film`, `shore_grade`): stagnant tannin/film ponds vs clear
//!      aerated riffles vs dry upland, plus causal wall-breach flush intervention.
//!   3. Conifer canopy shade + acidic pine-needle duff rings (`conifer_duff`) suppressing grass
//!      and forming `exposed_roots`, plus unified Palubicki / Pipe-Model `crown_dna` &
//!      `bud_export_meta` phototropic sky-gap steering and Shinozaki area coverage.
//!   4. Negative leak & invariant-violation mutants proving laws catch real physical bugs.
use super::*;
use std::collections::BTreeMap;
use wrela_host::WrelaHost;
use wrela_tune::world::World;

const WATERSHED_FILE: &str = "phase40_watershed.Wrela";

fn run_watershed_wasm(
    w: &mut OracleWorker,
    src: &str,
    ticks: usize,
) -> (Vec<u8>, BTreeMap<String, usize>) {
    let path = entry(WATERSHED_FILE);
    let linked = w.link_file(&path, src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let wasm = w
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(w, &linked.artifact).unwrap();
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&bytes);
    let schema: serde_json::Value =
        serde_json::from_slice(vm.manifest().unwrap().canonical()).unwrap();
    let cols: BTreeMap<String, usize> = schema["columns"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|col| {
            let name = col["name"].as_str()?.strip_prefix("field.")?;
            Some((name.to_owned(), col["off"].as_u64().unwrap() as usize))
        })
        .collect();
    for _ in 0..ticks {
        vm.step_v2(1_000_000_000).unwrap();
    }
    (vm.state().to_vec(), cols)
}

fn read_col_i32(state: &[u8], cols: &BTreeMap<String, usize>, name: &str, i: usize) -> i32 {
    let addr = cols[name] + i * 4;
    i32::from_le_bytes(state[addr..addr + 4].try_into().unwrap())
}

/// Builds a 16x16 (`256`-cell) cropped watershed fixture reusing the EXACT production `Watershed`
/// field declarations, `propose..commit_life` passes, and conservation laws, with a caller-supplied
/// `setup` pass before `propose` so controlled physical interventions run cleanly on `cross_check`.
fn ecology_intervention_fixture(setup_pass: &str, run_hydraulics: bool) -> String {
    let source = std::fs::read_to_string(entry(WATERSHED_FILE)).unwrap();
    let (header, rest) = source.split_once("  dynamics weather ").unwrap();
    let body = if run_hydraulics {
        let (_, from_propose) = rest.split_once("  dynamics propose ").unwrap();
        format!("  dynamics propose {from_propose}")
    } else {
        let (_, from_thermal) = rest.split_once("  dynamics thermal_state ").unwrap();
        format!("  dynamics thermal_state {from_thermal}")
    };
    let mut src = format!("{header}\n{setup_pass}\n{body}");
    // Replace 64x64 grid constants & exact 64x64 global conservation totals with 16x16 equivalents.
    for (from, to) in [
        ("grid2d(64,64)", "grid2d(16,16)"),
        ("  clock deep = @64x;\n", ""),
        ("@deep", "@fast"),
        ("i - 64", "i - 16"),
        ("i + 64", "i + 16"),
        ("i >= 64", "i >= 16"),
        ("i < 4032", "i < 240"),
        ("& 63", "& 15"),
        ("!= 63", "!= 15"),
        ("i >> 6", "i >> 4"),
        ("to_i32(c),64", "to_i32(c),16"),
        ("== 1310720;", "== 81920;"),
        ("== 786432;", "== 49152;"),
        ("== 30801920;", "== 1925120;"),
        ("== 393216;", "== 24576;"),
        ("== 2293760;", "== 143360;"),
    ] {
        assert!(src.contains(from), "stale watershed crop token: {from}");
        src = src.replace(from, to);
    }
    // Keep sun continuously overhead and non-covered in the 16x16 controlled bench
    // so lighting interventions depend strictly on canopy shade, never desk footprint or nightfall.
    src = src.replace(
        "let sun = if covered(column,row) { 0 } else { (sunlight*Sun__strength(epoch[c]))>>8 };",
        "let sun = sunlight;",
    );
    src
}

fn cross_check_fixture<T>(
    w: &mut OracleWorker,
    src: &str,
    steps: u32,
    f: impl FnOnce(&serde_json::Value, &World) -> T,
) -> T {
    let bytes = link(w, &entry(WATERSHED_FILE), src);
    let mut world = World::load_checked(w, &bytes).unwrap();
    let report = world.cross_check(steps).unwrap().clone();
    f(&report, &world)
}

#[test]
fn watershed_submerged_channel_drowning_and_germination_exclusion() {
    let mut w = worker();
    let base = std::fs::read_to_string(entry(WATERSHED_FILE)).unwrap();

    // (A) Full 64x64 production Watershed run (90 @deep epochs = 5,761 ticks):
    // Verify ZERO woody recruitment in submerged channels, persistent submerged channels
    // have ZERO live trees (alder + fir == 0), newly flooded stands actively drown into
    // `drowned_snag`, upland banks thrive, and ALL 6 conservation laws stay exact.
    let (state, cols) = run_watershed_wasm(&mut w, &base, 5761);
    let mut total_water = 0i64;
    let mut total_soil = 0i64;
    let mut total_energy = 0i64;
    let mut total_carbon = 0i64;
    let mut total_nutrient = 0i64;
    let mut total_oxygen = 0i64;
    let mut persistent_submerged_cells = 0usize;
    let mut active_drowning_snags = 0i64;
    let mut healthy_tree_cells = 0usize;
    let mut max_duff = 0i32;

    for i in 0..4096usize {
        let water = read_col_i32(&state, &cols, "water", i);
        let pore = read_col_i32(&state, &cols, "pore", i);
        let vapour = read_col_i32(&state, &cols, "vapour", i);
        let ice = read_col_i32(&state, &cols, "ice", i);
        let bio = read_col_i32(&state, &cols, "biomass", i);
        let bound = read_col_i32(&state, &cols, "bound", i);
        let soil = read_col_i32(&state, &cols, "soil", i);
        let load = read_col_i32(&state, &cols, "load", i);
        let susp = read_col_i32(&state, &cols, "suspended_sediment", i);
        let heat = read_col_i32(&state, &cols, "heat", i);
        let stock = read_col_i32(&state, &cols, "stock", i);
        let nutrient = read_col_i32(&state, &cols, "nutrient", i);
        let oxygen = read_col_i32(&state, &cols, "oxygen", i);
        let alder = read_col_i32(&state, &cols, "alder", i);
        let fir = read_col_i32(&state, &cols, "fir", i);
        let litter = read_col_i32(&state, &cols, "litter", i);
        let recruit = read_col_i32(&state, &cols, "recruit", i);
        let dieback = read_col_i32(&state, &cols, "dieback", i);
        let speed = read_col_i32(&state, &cols, "flow_speed", i);
        let snag = read_col_i32(&state, &cols, "drowned_snag", i);
        let inund = read_col_i32(&state, &cols, "inundation_ticks", i);
        let stag = read_col_i32(&state, &cols, "stagnation_ticks", i);
        let tannin = read_col_i32(&state, &cols, "dissolved_tannin", i);
        let film = read_col_i32(&state, &cols, "surface_film", i);
        let duff = read_col_i32(&state, &cols, "conifer_duff", i);
        let tree_cm = read_col_i32(&state, &cols, "tree_cm", i);
        let dna = read_col_i32(&state, &cols, "crown_dna", i);

        assert_eq!(bound, bio);
        assert_eq!(susp, load);
        assert!(snag >= 0 && snag <= litter, "snag {snag} > litter {litter} at {i}");
        active_drowning_snags += i64::from(snag);
        if water == 0 {
            assert_eq!((stag, tannin, film), (0, 0, 0), "dry cell {i} had phantom water quality");
        }
        // Strict germination exclusion: NO woody recruitment in submerged / active channels!
        if water > 8 || (water > 2 && speed > 8) || inund >= 4 {
            assert!(
                recruit != 6 && recruit != 7,
                "submerged channel cell {i} (water={water}, speed={speed}, inund={inund}) recruited woody species {recruit}!"
            );
        }
        // Any pre-existing tree caught in deep water MUST actively drown on every epoch!
        if water > 20 && alder + fir > 0 {
            assert!(
                (dieback == 6 || dieback == 7) && snag > 0,
                "deep-submerged tree at {i} (water={water}, inund={inund}, wood={}) must actively drown (dieback={dieback}, snag={snag})",
                alder + fir
            );
        }
        // Persistent deep channels (inund >= 120, water > 20) MUST have ZERO live trees!
        if water > 20 && inund >= 120 {
            persistent_submerged_cells += 1;
            assert_eq!(
                alder + fir,
                0,
                "persistent submerged channel cell {i} (water={water}, inund={inund}) must NEVER have live trees!"
            );
            assert_eq!(tree_cm, 0);
            assert_eq!(dna & 255, 0);
        }
        if alder + fir >= 3 {
            healthy_tree_cells += 1;
            assert!(tree_cm > 0);
            assert!((dna & 255) > 0, "live tree cell {i} must export Pipe-Model trunk_area");
            assert!(((dna >> 8) & 15) >= 1, "live tree cell {i} must export crown_depth");
        }
        max_duff = max_duff.max(duff);

        total_water += i64::from(water + pore + vapour + ice + bound);
        total_soil += i64::from(soil + load);
        total_energy += i64::from(heat + 16 * vapour - 4 * ice + 8 * bio);
        total_carbon += i64::from(stock + bio);
        total_nutrient += i64::from(nutrient + bio);
        total_oxygen += i64::from(2 * stock + 2 * oxygen + bio + water + vapour + pore + ice);
    }
    assert_eq!(total_water, 1_310_720);
    assert_eq!(total_soil, 786_432);
    assert_eq!(total_energy, 30_801_920);
    assert_eq!(total_carbon, 393_216);
    assert_eq!(total_nutrient, 393_216);
    assert_eq!(total_oxygen, 2_293_760);
    assert!(
        persistent_submerged_cells > 0 || active_drowning_snags > 0,
        "production watershed must exercise submerged channels ({persistent_submerged_cells}) or drowning snags ({active_drowning_snags})"
    );
    assert!(healthy_tree_cells > 50, "production watershed must grow upland/bank trees");
    assert!(max_duff > 0, "production watershed conifers must form acidic duff");
    eprintln!(
        "watershed_64x64: persistent_submerged={persistent_submerged_cells} drowning_snags={active_drowning_snags} healthy_trees={healthy_tree_cells} max_duff={max_duff}"
    );

    // (B) Controlled flood-inundation drowning vs drained-twin intervention (16x16 cropped):
    //   - Cell 18 (flooded fir, water=24) vs Cell 20 (drained fir twin, water=0)
    //   - Cell 22 (flooded alder, water=28) vs Cell 24 (drained alder twin, water=0)
    //   - Cell 26 (submerged bare bank, water=24) -> germination excluded!
    // Exact global totals conserved by shifting vapour <-> water / pore / biomass at tick 0!
    let setup = r#"
  field init_done[Cell] : i32 = 0 @world;
  dynamics setup @deep (locality: 0, rewind: none) {
    for c: Cell {
      let i = to_i32(c);
      let init = init_done[c] == 0;
      let is_f_fir = i == 18;
      let is_d_fir = i == 20;
      let is_f_ald = i == 22;
      let is_d_ald = i == 24;
      let is_sub_bare = i == 26;
      let w0 = if is_f_fir || is_sub_bare { 24 } else { if is_f_ald { 28 } else { 0 } };
      let p0 = 48;
      let f0 = if is_f_fir || is_d_fir { 3 } else { 0 };
      let a0 = if is_f_ald || is_d_ald { 3 } else { 0 };
      let bio0 = f0 + a0;
      let v0 = 320 - w0 - p0 - bio0;
      let h0 = 2400 + 16 * (320 - v0) - 8 * bio0;
      store water[c] = if init { w0 } else { water[c] };
      store pore[c] = if init { p0 } else { pore[c] };
      store vapour[c] = if init { v0 } else { vapour[c] };
      store heat[c] = if init { h0 } else { heat[c] };
      store fir[c] = if init { f0 } else { fir[c] };
      store fir_a[c] = if init { if f0 > 0 { (f0 << 24) | (10 << 18) | 42 } else { 0 } } else { fir_a[c] };
      store alder[c] = if init { a0 } else { alder[c] };
      store alder_a[c] = if init { if a0 > 0 { (a0 << 24) | (10 << 18) | 42 } else { 0 } } else { alder_a[c] };
      store biomass[c] = if init { bio0 } else { biomass[c] };
      store bound[c] = if init { bio0 } else { bound[c] };
      store stock[c] = if init { 96 - bio0 } else { stock[c] };
      store nutrient[c] = if init { 96 - bio0 } else { nutrient[c] };
      store oxygen[c] = if init { 24 + bio0 } else { oxygen[c] };
      store rock[c] = if init { 1024 } else { rock[c] };
      store init_done[c] = 1;
    }
  }
"#;
    let src = ecology_intervention_fixture(setup, false);
    cross_check_fixture(&mut w, &src, 16, |rep, world| {
        assert_eq!(rep["lawViolation"], false, "laws failed: {}", rep["lawMonitor"]);

        // Flooded fir (18) & flooded alder (22) MUST drown cleanly into litter + drowned_snag!
        for (label, idx) in [("flooded_fir", 18usize), ("flooded_alder", 22usize)] {
            assert_eq!(world.read_field::<i32>("fir", idx).unwrap(), 0, "{label} fir must drown");
            assert_eq!(world.read_field::<i32>("alder", idx).unwrap(), 0, "{label} alder must drown");
            assert_eq!(world.read_field::<i32>("tree_cm", idx).unwrap(), 0, "{label} tree_cm must be 0");
            assert_eq!(world.read_field::<i32>("drowned_snag", idx).unwrap(), 3, "{label} drowned_snag must conserve 3 wood units");
            assert!(world.read_field::<i32>("litter", idx).unwrap() >= 3, "{label} litter must hold conserved drowned wood");
            assert!(world.read_field::<i32>("inundation_ticks", idx).unwrap() > 0);
            let dna = world.read_field::<i32>("crown_dna", idx).unwrap();
            let meta = world.read_field::<i32>("bud_export_meta", idx).unwrap();
            assert_eq!(dna & 255, 0, "{label} trunk_area must drop to 0");
            assert_eq!((meta >> 24) & 15, 3, "{label} bud_export_meta must signal health_state=3 (drowned_snag)");
        }

        // Matched drained twins (20, 24) MUST stay alive with zero drowning!
        assert!(world.read_field::<i32>("fir", 20).unwrap() >= 3);
        assert_eq!(world.read_field::<i32>("drowned_snag", 20).unwrap(), 0);
        assert!(world.read_field::<i32>("tree_cm", 20).unwrap() > 0);
        assert!((world.read_field::<i32>("crown_dna", 20).unwrap() & 255) > 0);
        assert_eq!((world.read_field::<i32>("bud_export_meta", 20).unwrap() >> 24) & 15, 0);

        assert!(world.read_field::<i32>("alder", 24).unwrap() >= 3);
        assert_eq!(world.read_field::<i32>("drowned_snag", 24).unwrap(), 0);
        assert!(world.read_field::<i32>("tree_cm", 24).unwrap() > 0);
        assert!((world.read_field::<i32>("crown_dna", 24).unwrap() & 255) > 0);
        assert_eq!((world.read_field::<i32>("bud_export_meta", 24).unwrap() >> 24) & 15, 0);

        // Submerged bare cell (26) MUST reject woody germination!
        assert_eq!(world.read_field::<i32>("alder", 26).unwrap(), 0);
        assert_eq!(world.read_field::<i32>("fir", 26).unwrap(), 0);
    });
}

#[test]
fn watershed_water_quality_stagnant_tannin_film_vs_aerated_riffle() {
    let mut w = worker();

    // Controlled 16x16 twin-reach hydrodynamic fixture running real production hydraulics
    // (`propose`, `reserve`, `carry`, `settle`, `subsurface`, `thermal_state`, `exchange`...):
    //   - Pond at cell (2,2) = idx 34: enclosed flat depression surrounded by rock walls (`+1024`),
    //     holding standing water (`48`) + organic litter (`4`) + conifer duff (`64`) + snag (`2`).
    //   - Riffle channel along row z=10, x=2..=12 (idx 162..=172): steep downhill slope dropping
    //     `128` per cell eastward with sustained water pulse -> fast aerated flow!
    //   - Dry upland at cell (13,2) = idx 45: `water = 0`.
    let make_setup = |breach_pond: bool| {
        let wall_cond = if breach_pond {
            // Breach east lip of the pond (x==3, z==2) with a downhill drop to flush the pond!
            "let pond_wall = (x >= 1 && x <= 3 && z >= 1 && z <= 3) && !(x == 2 && z == 2) && !(x == 3 && z == 2);"
        } else {
            "let pond_wall = (x >= 1 && x <= 3 && z >= 1 && z <= 3) && !(x == 2 && z == 2);"
        };
        let breach_drop = if breach_pond {
            "if x >= 3 && x <= 6 && z == 2 { 2048 - (x - 2) * 256 } else"
        } else {
            "if false { 0 } else"
        };
        format!(
            r#"
  field init_done[Cell] : i32 = 0 @world;
  dynamics setup @deep (locality: 0, rewind: none) {{
    for c: Cell {{
      let i = to_i32(c);
      let x = i & 15;
      let z = i >> 4;
      let init = init_done[c] == 0;
      let is_pond = x == 2 && z == 2;
      {wall_cond}
      let is_riffle = z == 10 && x >= 1 && x <= 12;
      let is_riffle_head = z == 10 && x >= 1 && x <= 4;
      let w0 = if is_pond {{ 64 }} else {{ if is_riffle_head {{ 220 }} else {{ 0 }} }};
      let p0 = if is_pond || is_riffle {{ 48 }} else {{ 16 }};
      let lit0 = if is_pond || (z == 10 && x >= 5 && x <= 8) {{ 4 }} else {{ 0 }};
      let snag0 = if is_pond {{ 2 }} else {{ 0 }};
      let duff0 = if is_pond {{ 64 }} else {{ 0 }};
      let v0 = 320 - w0 - p0 - lit0;
      let h0 = 2400 + 16 * (320 - v0) - 8 * lit0;
      let bed0 = if pond_wall {{ 4096 }} else {{
        {breach_drop} {{
          if is_pond {{ 2048 }} else {{
            if is_riffle {{ 4096 - x * 64 }} else {{ 4096 }}
          }}
        }}
      }};
      let w_use = if init {{ w0 }} else {{ water[c] }};
      let p_use = if init {{ p0 }} else {{ pore[c] }};
      let bed_use = if init {{ bed0 }} else {{ rock[c] }};
      store water[c] = w_use;
      store pore[c] = p_use;
      store absorbed[c] = p_use;
      store vapour[c] = if init {{ v0 }} else {{ vapour[c] }};
      store heat[c] = if init {{ h0 }} else {{ heat[c] }};
      store litter[c] = if init {{ lit0 }} else {{ litter[c] }};
      store drowned_snag[c] = if init {{ snag0 }} else {{ drowned_snag[c] }};
      store conifer_duff[c] = if init {{ duff0 }} else {{ conifer_duff[c] }};
      store biomass[c] = if init {{ lit0 }} else {{ biomass[c] }};
      store bound[c] = if init {{ lit0 }} else {{ bound[c] }};
      store stock[c] = if init {{ 96 - lit0 }} else {{ stock[c] }};
      store nutrient[c] = if init {{ 96 - lit0 }} else {{ nutrient[c] }};
      store oxygen[c] = if init {{ 24 + lit0 }} else {{ oxygen[c] }};
      store rock[c] = bed_use;
      store level[c] = bed_use + soil[c] + ice[c] + w_use;
      store init_done[c] = 1;
    }}
  }}
"#
        )
    };

    let stagnant_src = ecology_intervention_fixture(&make_setup(false), true);
    let breached_src = ecology_intervention_fixture(&make_setup(true), true);

    let pond_idx = 2 * 16 + 2;
    let riffle_idx = 10 * 16 + 6;
    let dry_idx = 2 * 16 + 13;

    let (pond_stag, pond_tannin, pond_film) = cross_check_fixture(&mut w, &stagnant_src, 14, |rep_stag, w_stag| {
        assert_eq!(rep_stag["lawViolation"], false, "stagnant laws failed: {}", rep_stag["lawMonitor"]);

        // 1. Stagnant pond develops high stagnation_ticks, murky dissolved_tannin, glassy surface_film,
        //    and muddy/littered shore_grade!
        let pond_speed = w_stag.read_field::<i32>("flow_speed", pond_idx).unwrap();
        let pond_stag = w_stag.read_field::<i32>("stagnation_ticks", pond_idx).unwrap();
        let pond_tannin = w_stag.read_field::<i32>("dissolved_tannin", pond_idx).unwrap();
        let pond_film = w_stag.read_field::<i32>("surface_film", pond_idx).unwrap();
        let pond_shore = w_stag.read_field::<i32>("shore_grade", pond_idx).unwrap();
        let pond_mud = (pond_shore >> 8) & 255;
        let pond_lit_shore = (pond_shore >> 16) & 255;
        assert_eq!(pond_speed, 0, "enclosed pond must have zero flow_speed");
        assert!(pond_stag >= 12, "stagnant pond must accumulate residence time (got {pond_stag})");
        assert!(pond_tannin >= 40, "stagnant organic pond must leach murky tannin (got {pond_tannin})");
        assert!(pond_film >= 16, "calm tannin pond must grow glassy surface_film (got {pond_film})");
        assert!(pond_mud > 0 && pond_lit_shore > 0, "stagnant pond must form muddy/littered shore");

        // 2. Active riffle stays clear & aerated (zero stagnation/tannin/film, high flow_speed, higher pebble grade)!
        let rif_speed = w_stag.read_field::<i32>("flow_speed", riffle_idx).unwrap();
        let rif_stag = w_stag.read_field::<i32>("stagnation_ticks", riffle_idx).unwrap();
        let rif_tannin = w_stag.read_field::<i32>("dissolved_tannin", riffle_idx).unwrap();
        let rif_film = w_stag.read_field::<i32>("surface_film", riffle_idx).unwrap();
        let rif_shore = w_stag.read_field::<i32>("shore_grade", riffle_idx).unwrap();
        let rif_pebble = rif_shore & 255;
        let pond_pebble = pond_shore & 255;
        assert!(rif_speed >= 32, "sloped riffle must maintain fast flow (got {rif_speed})");
        assert_eq!(rif_stag, 0, "aerated riffle must clear stagnation");
        assert_eq!(rif_tannin, 0, "aerated riffle must flush dissolved tannin");
        assert_eq!(rif_film, 0, "turbulent riffle must disperse surface film");
        assert!(
            rif_pebble > pond_pebble,
            "fast riffle shore must grade more pebbly than stagnant pond ({rif_pebble} vs {pond_pebble})"
        );

        // 3. Dry upland strictly zero water quality!
        assert_eq!(w_stag.read_field::<i32>("water", dry_idx).unwrap(), 0);
        assert_eq!(w_stag.read_field::<i32>("stagnation_ticks", dry_idx).unwrap(), 0);
        assert_eq!(w_stag.read_field::<i32>("dissolved_tannin", dry_idx).unwrap(), 0);
        assert_eq!(w_stag.read_field::<i32>("surface_film", dry_idx).unwrap(), 0);
        (pond_stag, pond_tannin, pond_film)
    });

    // 4. Causal breach intervention: breaching the pond lip flushes water downhill and strictly
    //    reduces stagnation_ticks, dissolved_tannin, and surface_film!
    cross_check_fixture(&mut w, &breached_src, 14, |rep_br, w_br| {
        assert_eq!(rep_br["lawViolation"], false, "breached laws failed: {}", rep_br["lawMonitor"]);
        let br_stag = w_br.read_field::<i32>("stagnation_ticks", pond_idx).unwrap();
        let br_tannin = w_br.read_field::<i32>("dissolved_tannin", pond_idx).unwrap();
        let br_film = w_br.read_field::<i32>("surface_film", pond_idx).unwrap();
        assert!(
            br_stag < pond_stag && br_tannin < pond_tannin && br_film < pond_film,
            "breaching pond wall must flush stagnation/tannin/film: ({br_stag},{br_tannin},{br_film}) vs ({pond_stag},{pond_tannin},{pond_film})"
        );
    });
}

#[test]
fn watershed_conifer_shade_duff_ring_grass_suppression_and_palubicki_bridge() {
    let mut w = worker();

    // Controlled 16x16 conifer-grove vs sunlit-meadow + asymmetric phototropic neighbor test:
    //   - Conifer center at (4,4) = idx 68: `fir = 6`, `grass = 2`.
    //   - Conifer 1-cell ring at (5,4) = idx 69: `fir = 0`, `grass = 2` (receives adj_fir=6 shade & needle drop!).
    //   - Open sunlit meadow at (12,4) = idx 76: `fir = 0`, `grass = 2` (zero nearby conifers!).
    //   - Phototropic test A at (4,10) = idx 164 (`alder = 4`) with dense neighbor crown on WEST (3,10) (`fir = 8`) -> steers +X!
    //   - Phototropic test B at (10,10) = idx 170 (`alder = 4`) with dense neighbor crown on EAST (11,10) (`fir = 8`) -> steers -X!
    let setup = r#"
  field init_done[Cell] : i32 = 0 @world;
  dynamics setup @deep (locality: 0, rewind: none) {
    for c: Cell {
      let i = to_i32(c);
      let init = init_done[c] == 0;
      let is_con_center = i == 68;
      let is_con_ring = i == 69;
      let is_meadow = i == 76;
      let is_west_occ = i == 163;
      let is_photo_pos = i == 164;
      let is_photo_neg = i == 170;
      let is_east_occ = i == 171;
      let f0 = if is_con_center { 6 } else { if is_west_occ || is_east_occ { 8 } else { 0 } };
      let a0 = if is_photo_pos || is_photo_neg { 4 } else { 0 };
      let g0 = if is_con_center || is_con_ring || is_meadow { 2 } else { 0 };
      let bio0 = f0 + a0 + g0;
      let p0 = 48;
      let v0 = 320 - p0 - bio0;
      let h0 = 2400 + 16 * (320 - v0) - 8 * bio0;
      store water[c] = if init { 0 } else { water[c] };
      store pore[c] = if init { p0 } else { pore[c] };
      store vapour[c] = if init { v0 } else { vapour[c] };
      store heat[c] = if init { h0 } else { heat[c] };
      store fir[c] = if init { f0 } else { fir[c] };
      store fir_a[c] = if init { if f0 > 0 { (f0 << 24) | (10 << 18) | 17 } else { 0 } } else { fir_a[c] };
      store alder[c] = if init { a0 } else { alder[c] };
      store alder_a[c] = if init { if a0 > 0 { (a0 << 24) | (10 << 18) | 17 } else { 0 } } else { alder_a[c] };
      store grass[c] = if init { g0 } else { grass[c] };
      store grass_a[c] = if init { if g0 > 0 { (g0 << 24) | (5 << 18) | 17 } else { 0 } } else { grass_a[c] };
      store biomass[c] = if init { bio0 } else { biomass[c] };
      store bound[c] = if init { bio0 } else { bound[c] };
      store stock[c] = if init { 96 - bio0 } else { stock[c] };
      store nutrient[c] = if init { 96 - bio0 } else { nutrient[c] };
      store oxygen[c] = if init { 24 + bio0 } else { oxygen[c] };
      // Keep cell 76 (sunlit meadow) and open-sky gap cells 165 (east of 164) & 169 (west of 170)
      // as shallow rocky turf (soil=30 <= 32 excludes woody recruitment), shifting 3*162=486 soil
      // units to corner cell 0 so soil_closed stays 100% exact.
      let is_open_turf = is_meadow || i == 165 || i == 169;
      let soil0 = if is_open_turf { 30 } else { if i == 0 { 678 } else { 192 } };
      store soil[c] = if init { soil0 } else { soil[c] };
      store rock[c] = if init { 1024 } else { rock[c] };
      store init_done[c] = 1;
    }
  }
"#;
    let src = ecology_intervention_fixture(setup, false);
    cross_check_fixture(&mut w, &src, 16, |rep, world| {
        assert_eq!(rep["lawViolation"], false, "conifer fixture laws failed: {}", rep["lawMonitor"]);

        // 1. Conifer duff ring & evergreen shade hierarchy:
        let center_duff = world.read_field::<i32>("conifer_duff", 68).unwrap();
        let ring_duff = world.read_field::<i32>("conifer_duff", 69).unwrap();
        let meadow_duff = world.read_field::<i32>("conifer_duff", 76).unwrap();
        assert!(
            center_duff > ring_duff && ring_duff >= 24 && meadow_duff == 0,
            "acidic conifer duff must form a ring (center={center_duff}, ring={ring_duff}, meadow={meadow_duff})"
        );

        let center_light = world.read_field::<i32>("underlight", 68).unwrap();
        let ring_light = world.read_field::<i32>("underlight", 69).unwrap();
        let meadow_light = world.read_field::<i32>("underlight", 76).unwrap();
        assert!(
            center_light < ring_light && ring_light < meadow_light,
            "conifer canopy must cast graded shade (center={center_light}, ring={ring_light}, meadow={meadow_light})"
        );

        // 2. Grass suppression beneath conifer crown vs thriving open meadow + exposed roots!
        let center_grass = world.read_field::<i32>("grass", 68).unwrap();
        let meadow_grass = world.read_field::<i32>("grass", 76).unwrap();
        assert_eq!(center_grass, 0, "acidic duff + deep conifer shade must suppress grass to 0");
        assert!(meadow_grass >= 2, "open sunlit meadow must preserve/grow grass (got {meadow_grass})");
        assert!(world.read_field::<i32>("exposed_roots", 68).unwrap() > 0);
        assert_eq!(world.read_field::<i32>("exposed_roots", 76).unwrap(), 0);

        // 3. Unified Palubicki / Pipe-Model skeleton DNA (`crown_dna`) & phototropic sky-gap steering:
        let con_dna = world.read_field::<i32>("crown_dna", 68).unwrap();
        let ald_pos_dna = world.read_field::<i32>("crown_dna", 164).unwrap();
        let ald_neg_dna = world.read_field::<i32>("crown_dna", 170).unwrap();
        assert_eq!((con_dna >> 30) & 1, 1, "fir cell must set is_conifer=1 in crown_dna");
        assert_eq!((ald_pos_dna >> 30) & 1, 0, "alder cell must set is_conifer=0 in crown_dna");
        assert!((con_dna & 255) >= 12 && ((con_dna >> 8) & 15) >= 2);
        let photo_x_pos = ((ald_pos_dna >> 12) & 31) - 16;
        let photo_x_neg = ((ald_neg_dna >> 12) & 31) - 16;
        assert!(
            photo_x_pos > 0 && photo_x_neg < 0,
            "phototropism must steer away from shaded neighbor toward open sky gap (pos={photo_x_pos}, neg={photo_x_neg})"
        );
        // Pruned mask under dense conifer shade must be non-zero:
        assert!(((con_dna >> 22) & 255) > 0, "deep conifer shade must trigger lower-limb self-pruning mask");
    });
}

#[test]
fn watershed_ecology_hydro_negative_leak_and_invariant_mutants() {
    let mut w = worker();
    let setup = r#"
  field init_done[Cell] : i32 = 0 @world;
  dynamics setup @deep (locality: 0, rewind: none) {
    for c: Cell {
      let i = to_i32(c);
      let init = init_done[c] == 0;
      let is_f = i == 18;
      let w0 = if is_f { 24 } else { 0 };
      let f0 = if is_f { 3 } else { 0 };
      let p0 = 48;
      let v0 = 320 - w0 - p0 - f0;
      let h0 = 2400 + 16 * (320 - v0) - 8 * f0;
      store water[c] = if init { w0 } else { water[c] };
      store pore[c] = if init { p0 } else { pore[c] };
      store vapour[c] = if init { v0 } else { vapour[c] };
      store heat[c] = if init { h0 } else { heat[c] };
      store fir[c] = if init { f0 } else { fir[c] };
      store fir_a[c] = if init { if f0 > 0 { (f0 << 24) | (10 << 18) | 42 } else { 0 } } else { fir_a[c] };
      store biomass[c] = if init { f0 } else { biomass[c] };
      store bound[c] = if init { f0 } else { bound[c] };
      store stock[c] = if init { 96 - f0 } else { stock[c] };
      store nutrient[c] = if init { 96 - f0 } else { nutrient[c] };
      store oxygen[c] = if init { 24 + f0 } else { oxygen[c] };
      store load[c] = if init { if i == 19 { 4 } else { 0 } } else { load[c] };
      store soil[c] = if init { if i == 19 { 188 } else { 192 } } else { soil[c] };
      store rock[c] = if init { 1024 } else { rock[c] };
      store init_done[c] = 1;
    }
  }
"#;
    let clean = ecology_intervention_fixture(setup, false);
    cross_check_fixture(&mut w, &clean, 4, |clean_rep, _| {
        assert_eq!(clean_rep["lawViolation"], false);
    });

    // Mutant 1: Drowned wood dropped instead of transferred to litter -> trips `communities`!
    let leak_drowned_wood = clean.replace(
        "let next_litter = litter[c] + (if spent > 0 { 1 } else { 0 }) - release;",
        "let next_litter = litter[c] - release;",
    );
    // Mutant 2: Phantom drowned_snag exceeds litter -> trips `ecology_hydro_bounds`!
    let phantom_snag = clean.replace(
        "store drowned_snag[c] = clamp(drowned_snag[c] + (if drowned > 0 { 1 } else { 0 }), 0, next_litter);",
        "store drowned_snag[c] = next_litter + 1;",
    );
    // Mutant 3: Dry cell retains phantom dissolved_tannin -> trips `ecology_hydro_bounds`!
    let dry_tannin = clean.replace(
        "store dissolved_tannin[c] = next_tannin;",
        "store dissolved_tannin[c] = if water[c] == 0 { 12 } else { next_tannin };",
    );
    // Mutant 4: Stale suspended_sediment desynced from load -> trips `ecology_hydro_bounds`!
    let stale_sed = clean.replace(
        "store suspended_sediment[c] = load[c];",
        "store suspended_sediment[c] = 0;",
    );

    for (label, mutated, expected_law) in [
        ("drowned_wood_leak", leak_drowned_wood, "communities"),
        ("phantom_drowned_snag", phantom_snag, "ecology_hydro_bounds"),
        ("dry_phantom_tannin", dry_tannin, "ecology_hydro_bounds"),
        ("stale_suspended_sediment", stale_sed, "ecology_hydro_bounds"),
    ] {
        assert_ne!(mutated, clean, "mutant {label} must alter source");
        cross_check_fixture(&mut w, &mutated, 4, |rep, _| {
            assert_eq!(rep["lawViolation"], true, "mutant {label} MUST trigger lawViolation");
            assert!(
                rep["lawMonitor"][expected_law]["firstFailedStep"].is_number(),
                "mutant {label} must trip {expected_law}: {}",
                rep["lawMonitor"]
            );
        });
    }
}
