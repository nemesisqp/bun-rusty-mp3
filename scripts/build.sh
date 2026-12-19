#!/usr/bin/env bash
# Build both native modules:
#   bun-rusty-mp3.<triple>.node        main binding (rusty engine, MIT/Apache)
#   bun-rusty-mp3-flame.<triple>.node  FLAME engine (LGPL), loaded lazily
# Extra args (e.g. --target <triple> --cross-compile) pass to both.
# --debug as first arg builds without --release.
set -euo pipefail
cd "$(dirname "$0")/.."
RELEASE=--release
if [ "${1:-}" = "--debug" ]; then
  RELEASE=
  shift
fi
npx napi build --platform $RELEASE --js binding.js --dts lib/binding.d.ts "$@"
(cd flame-binding && npx napi build --platform $RELEASE --no-js \
  --dts flame-binding/flame-binding.d.ts --output-dir .. "$@")
