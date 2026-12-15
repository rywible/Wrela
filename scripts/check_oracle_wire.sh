#!/usr/bin/env bash
# Compare generated transport bindings, including byte fixtures from Lean.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:---check}" in
  --check|--write) ;;
  *) echo 'usage: scripts/check_oracle_wire.sh [--check|--write]' >&2; exit 2 ;;
esac
(cd spec && lake build wrela-codegen)
target=crates/wrela-tune/src/oracle_wire.rs
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
spec/.lake/build/bin/wrela-codegen --oracle-frame | rustfmt --edition 2021 --emit stdout > "$tmp"
test -s "$tmp"
if [[ "${1:---check}" == --write ]]; then
  cp "$tmp" "$target"
fi
diff -u "$target" "$tmp"
cargo test --offline --locked -p wrela-tune --lib oracle::wire::tests:: -- --test-threads=1
