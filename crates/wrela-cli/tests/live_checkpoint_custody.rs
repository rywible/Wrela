//! The same live checkpoint manager used by wrela spatial. Drop the whole
//! live session before restoring, from only committed artifacts and WAL.
//! The WAL store is in memory; this is not disk power-loss qualification.
use std::path::Path;
use wrela_cli::spatial_runtime::{
    CompiledWrelaWorld, LiveWrelaSpatialSession, SPATIAL_PAGE_WORDS, SpatialRuntimeError,
};
use wrela_host::time_schedule::Tick64;
use wrela_tune::oracle::OracleClient;

const FUEL: u64 = 200_000_000;

fn setup(compiled: CompiledWrelaWorld) -> LiveWrelaSpatialSession {
    let mut live = LiveWrelaSpatialSession::new(compiled, FUEL).unwrap();
    live.set_rollover_clock_position(Tick64::new(0, u32::MAX - 1)).unwrap();
    live.schedule_delayed_work(3, 0xA1).unwrap();
    live.schedule_delayed_work(4, 0xA2).unwrap();
    assert!(live.active_vm.push_channel("agent_cmd0", &3i32.to_le_bytes()).unwrap());
    live.branch_live("terrace").unwrap();
    live.schedule_delayed_work(2, 0xB1).unwrap();
    assert!(live.step_ticks(1).unwrap().is_empty());
    // The checkpoint is taken before this second queued movement is consumed.
    assert!(live.active_vm.push_channel("agent_cmd0", &3i32.to_le_bytes()).unwrap());
    live.schedule_delayed_work(5, 0xB2).unwrap();
    live
}

fn assert_frame(a: &LiveWrelaSpatialSession, b: &LiveWrelaSpatialSession) {
    assert_eq!(a.tick64, b.tick64);
    assert!(a.active_vm.state() == b.active_vm.state());
    assert!(a.active_vm.input() == b.active_vm.input());
    assert!(a.active_vm.output() == b.active_vm.output());
    assert_eq!(a.rollover_queue, b.rollover_queue);
    assert_eq!(a.session.active_branch, b.session.active_branch);
}

fn assert_full_paging_view(session: &LiveWrelaSpatialSession) {
    let branch = &session.session.active_branch;
    let pages = &session.session.branches[branch].world_pages;
    for (i, word) in session.active_vm.state().chunks_exact(4).enumerate() {
        let p = i / SPATIAL_PAGE_WORDS;
        let off = i % SPATIAL_PAGE_WORDS;
        assert_eq!(
            pages.read_word(p, off).unwrap(),
            i32::from_le_bytes(word.try_into().unwrap()),
            "{branch}, page={p}, offset={off}",
        );
    }
}

#[test]
fn cold_terrace_custody_keeps_home_and_active_branch_independent_across_rollover() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/NorthlightLiving.Wrela");
    let compiled = CompiledWrelaWorld::compile_from_file(
        &mut OracleClient::discover(None).unwrap().spawn_worker().unwrap(),
        &path,
    ).unwrap();
    // No compensating physical step can hide a stale page at word zero.
    let mut pristine = LiveWrelaSpatialSession::new(compiled.clone(), FUEL).unwrap();
    assert_full_paging_view(&pristine);
    pristine.session.trigger_e5_stop("initial_qualification_seal");
    assert!(pristine.set_rollover_clock_position(Tick64::new(0, 1)).is_err());
    assert_eq!(pristine.session.pending_e5_stop.as_ref().unwrap().reason,
        "initial_qualification_seal");
    assert_full_paging_view(&pristine);
    pristine.session.authorize_external_e5_resume();
    pristine.set_rollover_clock_position(Tick64::new(0, u32::MAX - 1)).unwrap();
    assert_full_paging_view(&pristine);
    let (mut at_origin, _) = LiveWrelaSpatialSession::cold_restore(
        compiled.clone(), &pristine.durable_superblock, &pristine.wal, None, FUEL,
    ).unwrap();
    assert_frame(&pristine, &at_origin);
    assert_full_paging_view(&at_origin);
    at_origin.branch_live("no_step_child").unwrap();
    assert_full_paging_view(&at_origin);
    at_origin.return_home_live().unwrap();
    assert_full_paging_view(&at_origin);
    let (cold_home, _) = LiveWrelaSpatialSession::cold_restore(
        compiled.clone(), &at_origin.durable_superblock, &at_origin.wal, None, FUEL,
    ).unwrap();
    assert_frame(&at_origin, &cold_home);
    assert_full_paging_view(&cold_home);

    let mut uninterrupted = setup(compiled.clone());
    let mut live = setup(compiled.clone());
    assert_frame(&live, &uninterrupted);
    assert_full_paging_view(&live);
    assert!(live.active_vm.state().len() > 2 * SPATIAL_PAGE_WORDS * 4);

    let last = live.active_superblock_gen().unwrap();
    let tear = live.simulate_power_loss_tear_mid_write().unwrap();
    assert_eq!(tear.lost_uncommitted_tick64, Tick64::new(1, 0));
    assert_eq!(tear.last_committed_gen, last);
    let sb = live.durable_superblock.clone();
    let wal = std::mem::take(&mut live.wal);
    drop(live);

    // Mutation controls: neither a dropped history segment nor a damaged
    // non-state segment may claim successful recovery from the exact root.
    let mut missing = wal.clone();
    missing.remove(&2);
    assert!(matches!(
        LiveWrelaSpatialSession::cold_restore(compiled.clone(), &sb, &missing, Some(last), FUEL),
        Err(SpatialRuntimeError::MissingWalRecord { wal_head: 2 }),
    ));
    let mut damaged = wal.clone();
    let head = sb.recover_highest_valid().unwrap().wal_head;
    damaged.get_mut(&head).unwrap().output_bytes[0] ^= 1;
    assert!(matches!(
        LiveWrelaSpatialSession::cold_restore(compiled.clone(), &sb, &damaged, Some(last), FUEL),
        Err(SpatialRuntimeError::CheckpointHashMismatch { .. }),
    ));

    let (mut recovered, report) = LiveWrelaSpatialSession::cold_restore(
        compiled.clone(), &sb, &wal, Some(last), FUEL,
    ).unwrap();
    assert_eq!(report.restored_branch, "terrace");
    assert_eq!(recovered.session.branches.len(), 2);
    assert_frame(&recovered, &uninterrupted);
    assert_full_paging_view(&recovered);
    let first = recovered.step_ticks(1).unwrap();
    assert_eq!(first, uninterrupted.step_ticks(1).unwrap());
    assert_eq!(first.iter().map(|w| (w.due, w.seq, w.payload)).collect::<Vec<_>>(),
        vec![(Tick64::new(1, 0), 3, 0xB1)]);
    assert_frame(&recovered, &uninterrupted);
    assert_full_paging_view(&recovered);

    // A second cold cut immediately after firing cannot make the committed
    // receipt fire again. Its stable ID is already in the committed WAL.
    let (mut second, _) = LiveWrelaSpatialSession::cold_restore(
        compiled, &recovered.durable_superblock, &recovered.wal, None, FUEL,
    ).unwrap();
    let due_head = second.durable_superblock.recover_highest_valid().unwrap().wal_head;
    assert_eq!(second.wal[&due_head].fired_work, first);
    let child = second.step_ticks(1).unwrap();
    assert_eq!(child, uninterrupted.step_ticks(1).unwrap());
    assert_eq!(child.iter().map(|w| w.payload).collect::<Vec<_>>(), [0xA1]);

    second.return_home_live().unwrap();
    uninterrupted.return_home_live().unwrap();
    assert_frame(&second, &uninterrupted);
    assert!(second.session.branches["terrace"].paused_delta_tau_zero);
    assert_eq!(second.tick64, Tick64::new(0, u32::MAX - 1));
    assert_full_paging_view(&second);
    assert!(second.set_rollover_clock_position(Tick64::ZERO).is_err());
    let home = second.step_ticks(7).unwrap();
    assert_eq!(home, uninterrupted.step_ticks(7).unwrap());
    assert_eq!(home.iter().map(|w| w.payload).collect::<Vec<_>>(), [0xA1, 0xA2]);
    assert_frame(&second, &uninterrupted);
    assert_full_paging_view(&second);
}
