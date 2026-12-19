# flame-rs

Pure-Rust port of **FLAME** — Forecast's modifications to the
[LAME](https://lame.sourceforge.io/) MP3 encoder, optimized for
podcasts (CBR 64–128 kbps) — by Marco Arment
(<https://github.com/marcoarment/flame>).

This crate ports the CBR **encode** path of FLAME's modified
libmp3lame to Rust, aiming for bit-exact output against the C
reference build. It exists to serve as an additional encoder engine
in `bun-rusty-mp3`; it does not replace the existing rusty_mp3
engine or decoder.

## Status

Port complete and integrated (2026-12-19). ~45k lines of Rust,
212 unit tests, clippy `-D warnings` + fmt clean. **Byte-identical
to the C reference built scalar/no-fast-math**
(`-O2 -fno-fast-math -ffp-contract=off`, no LAME vector routines)
on all 25 golden cases (4 signals × bitrates, mono/stereo) plus 8
extra configurations (NN options, `rdo_ms`, lookahead 0/1,
`enabled=0`). The upstream CLI build (`-O3 -ffast-math` + SSE
dispatch) diverges from both — C-vs-C across those flags differs in
most frames, as the RDO solver is FP-sensitive; the scalar build is
the parity gate (see `tests/golden/manifest.json`).

Integrated into `bun-rusty-mp3` as `{ engine: 'flame' | 'auto' }`
(vendored under `bun-rusty-mp3/flame-rs/`; this standalone copy is
the development tree — keep them in sync). Release encode fits a
2 MiB stack. Speed on the test VM: 11–22× realtime (scalar C ~36×,
optimized C CLI ~42×, rusty_mp3 130–245×).

## License

LGPL-2.0-or-later, same as LAME and FLAME. See `COPYING`.
The LAME library is copyright the LAME developers; FLAME
modifications are copyright Forecast / Marco Arment. This Rust port
is a derivative work and carries the same license.
