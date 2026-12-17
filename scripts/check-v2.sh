#!/usr/bin/env bash
# Keep Lake linking separate from worker and adapter tests.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-quick}" in
  quick|all|matrix) ;;
  *) echo "usage: scripts/check-v2.sh [quick|all|matrix]" >&2; exit 2 ;;
esac
python3 -B scripts/check_native_visuals.py
python3 -B scripts/native_visuals_test.py
python3 -B scripts/v2_matrix_test.py
(cd spec && lake build && lake env lean --run WrelaFrontierSmoke.lean && lake env lean --run WrelaDirectSmoke.lean && lake env lean --run WrelaOrderedSmoke.lean && lake env lean --run WrelaOrderedWasmSmoke.lean && lake env lean --run WrelaAdjointSmoke.lean && lake env lean --run WrelaLineSmoke.lean && lake env lean --run WrelaLaneSmoke.lean && lake env lean --run WrelaTileArgsSmoke.lean && lake env lean --run WrelaClockSmoke.lean && ./check-axioms.sh && ./test-cli.sh)
(cd spec && lake env lean --run WrelaHistorySmoke.lean "${1:-quick}" && lake env lean --run WrelaRolloverSmoke.lean && lake env lean --run WrelaLedgerSmoke.lean && lake env lean --run WrelaTimeWarpSmoke.lean && lake env lean --run WrelaCertsSmoke.lean)
(cd spec && lake env lean -j1 --run WrelaNorthlightRolloverSmoke.lean)
(cd spec && lake env lean -j1 --run WrelaNativeRigSmoke.lean)
(cd spec && lake env lean -j1 --run WrelaMillApertureSmoke.lean)
(cd spec && lake env lean -j1 --run WrelaLocalResponseSmoke.lean)
(cd spec && lake env lean -j1 --run WrelaResidentTileSmoke.lean)
(cd spec && lake env lean -j1 --run WrelaSubgoalReachSmoke.lean)
(cd spec && lake env lean -j1 --run WrelaDeltaCreditSmoke.lean)
(cd spec && lake env lean -j1 --run WrelaModuleWorldDefaultsSmoke.lean)
(cd spec && lake env lean -j1 --run WrelaStepChoiceSmoke.lean)
export WRELA_ORACLE="$PWD/spec/.lake/build/bin/wrela-oracle"
cargo build --offline --locked -p wrela-cli -p wrela-exec
export WRELA_EXEC="$PWD/target/debug/wrela-exec"
target/debug/wrela prove cartridges/examples/Transfer.Wrela --v2 --require-all
target/debug/wrela run cartridges/witness/planet_chart.Wrela --verify wasm --ticks 1
target/debug/wrela run cartridges/bench_v2/phase40_site_insolation.Wrela --verify wasm --ticks 1
target/debug/wrela run cartridges/bench_v2/phase40_tangent_solar.Wrela --verify wasm --ticks 1
target/debug/wrela run cartridges/bench_v2/phase40_solar_tangent_sites.Wrela --verify wasm --ticks 1
target/debug/wrela prove cartridges/showcase/SimWorld.Wrela --v2 --require-all \
  --require-integer energy_closed
target/debug/wrela prove cartridges/showcase/EmbodiedWorld.Wrela --v2 --require-all --require-settlement --require-payment \
  --require-integer heat_closed --require-integer light_closed --require-integer sound_closed \
  --require-integer scent_closed --require-integer body_energy_closed
(cd spec && lake env lean -j1 --run WrelaChartSmoke.lean)
python3 -B scripts/v2_architecture_test.py
python3 -B scripts/v2_architecture.py
python3 -B scripts/v2_discriminate_test.py
if [ "${1:-quick}" = quick ]; then
  python3 -B scripts/v2_discriminate.py --challenge
else
  python3 -B scripts/v2_discriminate.py --hardware
fi
python3 scripts/v2_watch_test.py
if [ "${1:-quick}" != matrix ]; then
  python3 -B scripts/v2_hidden_law.py
fi
case "${1:-quick}" in
  all)
    python3 -B scripts/v2_architecture_live_test.py
    scripts/check_oracle_wire.sh
    export WRELA_COLD_CHECKS=1
    set -- --workspace --no-fail-fast
    ;;
  quick)
    python3 -B scripts/v2_rank.py --small
    python3 -B scripts/v2_memory.py --small
    python3 -B scripts/v2_phasor.py --small
    python3 -B scripts/v2_settlement.py --small
    python3 -B scripts/v2_payment.py --small
    python3 -B scripts/v2_sight.py --small
    python3 -B scripts/v2_history.py --small
    set -- -p wrela-cli --test phase38_e2e contract_ -- --skip contract_real_showcases --skip contract_morton --skip contract_multiword --skip contract_contacts ;;
  matrix) exec python3 scripts/v2_matrix.py --repeats 3 ;;
esac
log=$(mktemp)
trap 'rm -f "$log"' EXIT
if [ "$1" = "--workspace" ]; then set -- "$@" --; fi
cargo test --offline --locked "$@" --test-threads=1 2>&1 | tee "$log"
for test in sum_law recovered_endpoint strict_proofs driven_transport ordered_columns exact_scanout word_regions clocked_refresh split_loops rectangular_neighbors message_transform; do
  grep -Eq "^test contract_${test}.* \.\.\. ok$" "$log" || { echo "missing contract test $test" >&2; exit 1; }
done
if [ "$1" = "--workspace" ]; then
  required=(
    session::operands::tests::operand_descriptor_cannot_stand_in_for_the_payload
    oracle::wire::tests::frames_match_lean_product_codec
    oracle::wire::tests::rejects_noncanonical_and_overlong_frames
    nested_lowering_location_uses_the_linked_bytes
    persistent_worker_reloads_state_across_failed_and_cached_requests
    wrela_dst_subcommand_invokes_lean_compiler_dst
    store_requires_irreversible_scope_and_keeps_blanket
    next_packet_must_replace_the_previous_one
    private_history_protects_every_commit_and_rejects_world_injection
    packet_codec_preserves_signed_lanes_and_copy_boundaries
    packet_projection_guards_and_table_conflict
    tests::table_image_preserves_slots_and_present_zero
    failed_table_insert_keeps_prior_vector_stream
    controller_cannot_hide_scene_queries_in_steps
    time_bridge::tests::changing_denominator_and_nonzero_entry
    time_bridge::tests::deadline_and_pause
    time_bridge::tests::ramp_and_reversal
    time_bridge::timebase_tests::fractional_pause_and_counter_frequency
    time_bridge::timebase_tests::fraction_order_has_no_product_overflow
    dense_gather_and_signed_euclidean_division
    subfaces::invalid_subface_and_duplicate_release_fail_at_the_first_bad_boundary
    subfaces::counted_subfaces_change_cover_at_delivery_without_exposing_future_stock
    matter::calorimeter_obeys_elements_work_limits_and_thermal_descent
    matter::calorimeter_rejects_lost_gas_free_work_and_unstable_contact
    compiled_readout_checks_visibility_width_and_addressing
    hydraulic_progress_requires_a_positive_rotating_grant
    supported_pressure_survives_quantization_and_reverses_without_ghost_flow
    pulse_matches_pascal_at_every_prefix_across_a_workgroup
    subquantum_advection_never_debits_a_rejected_or_empty_source
    paired_cut_forwards_an_odd_partial_workgroup_and_held_rows
    session::cut_tests::paired_cut_rejects_bad_ownership_or_missing_dispatch
    input_order_empty_rings_and_rejected_tape_preserve_the_trace
    world::live::archive::equal_digest_does_not_accept_changed_page
    world::live::tests::crossing_depends_on_incoming_run_and_requires_rearming
    inspect::replicas::unsigned_delay_uses_each_entering_tick_on_both_sides_of_the_sign_bit
    inspect::replicas::changed_device_slot_reports_the_first_owner_and_preserves_last_commit
    failed_batch_or_replica_commits_no_prefix
    stopped_attempt_restores_without_committing_or_resuming
    restored_crossing_requires_exact_control_and_history
    stored_indices_cannot_cross_a_column_through_an_alias
    checked_initial_frame_matches_explicit_zero_step_replay
    resident_display_rejects_an_invalid_eye_without_changing_the_paused_image
    observe_wasm_matches_parir_and_metal_on_odd_tails_and_signed_spectra
    observe_wasm_distinguishes_a_rebased_sphere_from_overflow
    observe_4k_compares_every_terrain_byte_in_order_across_the_transport_limit
    simultaneous_rhs_and_ordered_stores_on_odd_length_columns
    receipt_and_aliasing_are_distinct_obligations
    resident_storage_is_limited_by_bytes_and_handles_many_columns
    body_schema_swaps_axes_and_rejects_a_duplicated_axis
    bounded_steering_changes_the_hit_and_never_silently_clips
    every_command_has_a_paid_physical_effect
    packed_segment_gate_and_redirected_speaker
    hearing_requires_paid_range_and_both_referent_paths
    held_agreement_checks_enrollment_recurrence_and_every_word
    between_sample_failure_rejects_endpoint_on_every_cli_route
    inspect_readback_checks_rgb_and_wht_before_publishing_bytes
    point_field_checks_address_before_allocation
    point_sources_move_conservatively_on_every_backend
    ordered_sum_proofs_reject_wrong_initial_state_and_late_leak
    integer_ledger_requires_ownership_range_and_a_matched_credit
    body_energy_proof_disallows_an_unbilled_credit
    conduction_distinguishes_overdraft_from_modular_balance
    conduction_checks_actual_neighbors_and_source_dependencies
    require_integer_rejects_a_modular_only_or_absent_law
    hidden_referent_preserves_all_pixels_and_walsh_coefficients
    fovea_receives_observed_wht_and_rejects_wrong_zoom
    masked_and_visible_agents_swap_places
    redirected_ray_fails_at_first_sample
    beyond_range_is_a_miss_even_on_an_exact_step
    emitted_wasm_and_metal_match_reference
    worker_matches_one_shot_on_500_worlds
    browser_loads_v2_build_and_rejects_mismatches
  )
  case "$(uname -s)" in
    Darwin|Linux) required+=(raw_clock::tests::counts_are_monotone_and_match_nanosecond_scale) ;;
  esac
  for test in "${required[@]}"; do
    grep -Eq "^test ${test} \.\.\. ok$" "$log" || { echo "missing integration test $test" >&2; exit 1; }
  done
  for test in real_showcases morton multiword contacts; do
    grep -Eq "^test contract_${test}.* \.\.\. ok$" "$log" || { echo "missing contract test $test" >&2; exit 1; }
  done
  python3 -B scripts/check_live_wiring.py --cargo-log "$log"
  # Workspace tests may relink the CLI with a different feature set.
  cargo build --offline --locked -p wrela-cli
  python3 -B scripts/v2_worker_frame.py --cap
  python3 -B scripts/v2_rank.py
  python3 -B scripts/v2_memory.py
  python3 -B scripts/v2_phasor.py
  python3 -B scripts/v2_settlement.py
  python3 -B scripts/v2_payment.py
  python3 -B scripts/v2_sight.py
  python3 -B scripts/v2_history.py
  python3 -B scripts/v2_watch_test.py --case fresh --samples 2
  python3 -B scripts/v2_seam.py
  python3 -B scripts/v2_seam_faults.py
  python3 -B scripts/v2_seam_watch.py
  python3 -B scripts/v2_walk_test.py --verify
  python3 -B scripts/v2_watershed_test.py --verify
  case "$(uname -s)" in
    Darwin|Linux) python3 -B scripts/v2_clock.py ;;
  esac
  python3 -B scripts/v2_differential.py
  python3 -B scripts/v2_differential.py --seed 9111 --cases 500 --vectors
  python3 -B scripts/v2_ad.py
  python3 -B scripts/v2_spectral.py
fi
