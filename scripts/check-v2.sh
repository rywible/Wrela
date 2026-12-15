#!/usr/bin/env bash
# Keep Lake linking separate from worker and adapter tests.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-quick}" in
  quick|all|matrix) ;;
  *) echo "usage: scripts/check-v2.sh [quick|all|matrix]" >&2; exit 2 ;;
esac
(cd spec && lake build && ./check-axioms.sh && ./test-cli.sh)
export WRELA_ORACLE="$PWD/spec/.lake/build/bin/wrela-oracle"
cargo build --offline --locked -p wrela-cli
target/debug/wrela prove cartridges/examples/Transfer.Wrela --v2 --require-all
python3 scripts/v2_watch_test.py
case "${1:-quick}" in
  all) set -- --workspace --no-fail-fast ;;
  quick) set -- -p wrela-cli --test phase38_e2e contract_ -- --skip contract_real_showcases --skip contract_morton --skip contract_multiword --skip contract_contacts ;;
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
  for test in emitted_wasm_and_metal_match_reference worker_matches_one_shot_on_500_worlds browser_loads_v2_build_and_rejects_mismatches; do
    grep -Eq "^test ${test} \.\.\. ok$" "$log" || { echo "missing integration test $test" >&2; exit 1; }
  done
  for test in real_showcases morton multiword contacts; do
    grep -Eq "^test contract_${test}.* \.\.\. ok$" "$log" || { echo "missing contract test $test" >&2; exit 1; }
  done
  # Workspace tests may relink the CLI with a different feature set.
  cargo build --offline --locked -p wrela-cli
  python3 -B scripts/v2_differential.py
  python3 -B scripts/v2_differential.py --seed 9111 --cases 500 --vectors
  python3 -B scripts/v2_ad.py
fi
