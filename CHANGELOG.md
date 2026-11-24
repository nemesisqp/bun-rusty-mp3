# Changelog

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
