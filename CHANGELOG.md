# Changelog

## 0.4.0 — unreleased

- Rebase the `rusty` engine onto rusty_mp3 1.8.1 (from 1.7.0).
  Encoder output changes at every setting (upstream 1.8.0 encoder
  quality work; upstream reports PEAQ +0.15 avg at CBR 96); CBR
  sizes are unchanged, VBR q4 output measured ~3% smaller on the
  test material. Decoder output is byte-identical to 1.7.0
  (verified). Faster: measured on the test VM (x86-64), encode
  ~1.05x across mono 64k / stereo 128k / stereo 320k / VBR q4,
  decode unchanged within noise — upstream's big 1.7.1/1.8.x
  speedups are on aarch64 (NEON) and wasm+simd128 (decode up to
  1.47–1.71x on wasm+simd128, 1.07–1.26x aarch64, per upstream).
  Round-trip RMS error at stereo 128k on the bench material
  improves slightly (0.0252 -> 0.0249). API unchanged; upstream's
  `encode_f32_parallel` is not exposed (the binding is streaming).
  The `flame` engine is untouched.

## 0.3.0 — 2026-12-21

- Rebase the `rusty` engine onto rusty_mp3 1.7.0 (from 1.2.5).
  Encoder output changes at every setting (upstream 1.5.0 masking
  model + bitrate-following cutoff, 1.6.0 deterministic
  cross-platform math); sizes at CBR are unchanged. Faster:
  measured on the test VM, mono 64k encode 1.26x, stereo 320k
  1.38x, decode 1.09x vs 1.2.5. CBR now streams frames during
  `encodeBuffer()` instead of banking everything until `flush()`
  (bounded memory on long inputs; collect-then-flush unchanged).
  VBR frames are sized by content (speech at q4 drops from a fixed
  160 kbps average to ~112 mono / ~141 stereo; noise correctly
  gets more bits). Trade-off: white-noise waveform RMS error at
  128 kbps rises 0.062 -> 0.106 (the cutoff), still below lamejs
  (0.124); speech log-spectral distance is ~unchanged. The `flame`
  engine is untouched.

## 0.2.1 — 2026-12-19

- Fix: the FLAME native module was missing from the published
  platform packages in 0.2.0 (napi's generated `files` list only
  named the main binary), so `engine: 'flame'` could not load.
  The rusty default was unaffected.


## 0.2.0 — 2026-12-19

- **New encoder engine: `flame`.** `new Mp3Encoder(ch, rate, kbps,
  { engine: 'flame' })` encodes with FLAME (Forecast's LAME
  modifications) ported to Rust in the vendored `flame-rs/` crate
  (LGPL-2.0-or-later; the binding itself stays MIT). It ships as a
  separate native module (`bun-rusty-mp3-flame.<triple>.node`) loaded
  lazily only when selected — the main binary contains no FLAME code.
  No automatic engine selection: the default flow is unchanged. Higher quality
  at low CBR bitrates (real TTS voice LSD at 64k mono: 3.9 vs
  5.8 dB); CBR only, 44.1/48 kHz, <= 160 kbps/channel, no tag frame,
  encoder delay 576. `encoder.engine` reports the running engine.
  Default remains `rusty` — existing callers are unchanged.
  The port is byte-identical to the scalar no-fast-math C reference
  on all 25 golden cases plus 8 extra configurations
  (`flame-rs/tests/golden/`). 51 JS tests (43 existing + 8 flame).
  Speed after optimization (boxed lookahead ring, runtime
  AVX2/AVX-512 dispatch on the table scans): ~35x realtime mono
  64k on the test VM, at parity with the scalar C reference on
  stereo, output bytes unchanged.

## 0.1.3 — 2026-12-13

- **rusty_mp3 1.2.2 → 1.2.5** (exact pin). Upstream since 1.2.2:
  1.2.3 cut encoder instructions 41–44% (per-table codeword-length
  arrays, bounds-check-free FFT butterflies, 64-bit accumulator in
  the bit writer, interchanged long-block MDCT loop) with
  byte-identical output; 1.2.4 made the decoder 1.12× faster in wall
  time (second-level Huffman table, no redundant zero-fills),
  also byte-identical; 1.2.5 is a first hardening audit with two
  fuzz-found decoder fixes. No binding code changed.
- **Encode output verified byte-identical** to 1.2.2: a
  deterministic A/B probe (6 cases, stereo/mono sine, chirp+noise
  at 128k / 320k / VBR) gave the same lengths and sha256 hashes
  under both versions (e.g. stereo sine 128k: 160545 bytes,
  `0f62acf3…`; VBR q2: 235809 bytes, `0ba51ca4…`).
- Full suite green on the new codec: 43 JS + 6 Rust tests (Node 24
  + Bun 1.4.4), clippy / fmt / typecheck clean.
- Benchmarks re-run against 1.2.5 — see `README.md` /
  `docs/PERFORMANCE.md`: encode **1.34–1.42× faster than 1.2.2**
  (same-day back-to-back run, quiet VM), so speedups vs lamejs are
  now **2.4–11.1×**. Decode is unchanged within measurement noise
  on this VM (10 s case: 590→643× Bun, 624→608× Node; 60 s probe:
  Bun 95.7→92.5 ms, Node 96.4→97.5 ms median) — upstream's 1.12×
  decode claim, measured on a 60-minute stream on a dedicated core,
  does not reproduce here.

## 0.1.2 — 2026-11-24

- **rusty_mp3 1.0.6 → 1.2.2** (exact pin). Upstream since 1.0.6:
  1.1.0 added MPEG-1/2 Layer I + II decoding; 1.2.0 made the
  decoder refuse frames that cannot be decoded sanely and moved
  `MP3_ISA` / `MP3_CENSUS` behind the `env-tuning` feature (default
  off); 1.2.1 / 1.2.2 are dependency updates. No binding code
  changed — the encoder API and `src/encode/` are untouched
  upstream.
- **Encode output verified byte-identical** to 1.0.6: a
  deterministic A/B probe (6 cases, stereo/mono sine, chirp+noise
  at 128k / 320k / VBR) gave the same lengths and hashes under both
  versions.
- Full suite green on the new codec: 43 JS + 6 Rust tests (Node 24
  + Bun 1.4.4), clippy / fmt / typecheck clean, example
  byte-identical on Node + Bun (17097 bytes, RMS 0.00006).
- Benchmarks re-run against 1.2.2 — see `README.md` /
  `docs/PERFORMANCE.md`: speedups **2.4–8.0×** vs lamejs (same
  2–8× range as 1.0.6); decode faster, 461→590× realtime on Bun
  and 600→624× on Node. The re-run VM was heavily loaded (load
  2.8–4.3), so absolute ms are inflated vs the 1.0.6 run — the
  relative speedups are the comparable number.

## 0.1.1 — 2026-11-17

Release to validate npm trusted publishing (OIDC). The release
workflow was migrated to OIDC in 07f0c61; no code changes.

## 0.1.0 — 2026-11-15

First release (code complete; npm publish pending the owner's token).

- **Mp3Encoder** — drop-in replacement for `@breezystack/lamejs`
  1.2.7: `new Mp3Encoder(channels, sampleRate, kbps)`,
  `encodeBuffer(left, right?)`, `flush()`. Backed by `rusty_mp3`
  1.0.6 (exact pin), pure Rust, no C/FFI.
- **Mp3Decoder** — whole-slice decode (`decode` → `Int16Array`,
  `decodeFloat32` → `Float32Array`), tag-aware: skips the leading
  Xing/Info frame so round trips align at the 1057-sample codec delay.
- **WavHeader** — `readHeader(DataView)` / `toBuffer()`, for full
  lamejs compatibility.
- Extras: VBR mode (`{ vbr }` / `{ vbrQuality }`), `encodeInterleaved`,
  `encodeInto` / `flushInto` (zero-alloc), snapped-bitrate reporting.
- 43 JS tests + 6 Rust unit tests (Node + Bun), ffmpeg interop tests,
  honest benchmarks in `README.md` / `docs/PERFORMANCE.md`:
  **2–8× faster than lamejs** to encode (Bun 1.4.4 / Node 24),
  461–600× realtime to decode.
- Prebuilt binaries for 7 targets (macOS arm64, Windows x64/arm64,
  Linux x64/arm64 glibc + musl); no source-build fallback
  (`ERR_BUN_RUSTY_MP3_NO_PREBUILT`).
- Known behaviour, documented not hidden: CBR MPEG-1 at ≤ 256 kbps
  uses rusty_mp3's reservoir mode, so `encodeBuffer()` returns empty
  until `flush()` (see `docs/DESIGN.md`).
