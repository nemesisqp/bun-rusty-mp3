# Porting FLAME to Rust — plan and conventions

Mode: **production** (15y-senior-coding-standards §0). Owner's repo,
so those standards override conflicting code conventions; conflicts
are noted here and in reports.

## Outcome (2026-12-19)

Done: byte-identical vs scalar no-fast-math C on 25/25 golden cases
+ 8 extra configs; integrated into bun-rusty-mp3 as the `flame`
engine (default stays `rusty`). The one serious bug found by the
golden gate: `flame_cbr_frame` mem::take-n the head frame out of
the queue before `fq_plan`, which reads the head frame from the
queue — plan saw a default frame and budgeted 0 bits. Fixed by
putting the frame back for the plan call. CLI fast-math/SIMD
divergence is inherent FP sensitivity (C-vs-C also diverges), not a
port defect.

## Goal

Bit-exact CBR MP3 encode vs the C FLAME reference build
(`~/workspace/flame-upstream`, commit 1a4f065), for the FLAME-active
range: CBR, 44.1/48 kHz, mono/stereo, up to 160 kbps/channel.
Outside that range the host library keeps using rusty_mp3; this
crate only needs to be correct where FLAME is active, and must
refuse (typed error) outside it rather than silently mis-encode.

## Scope (measured 2026-12-19)

FLAME delta vs LAME 4.1 beta 1: 17,204 added C lines, of which
`flame_quant.h` is 14,774. Encode-path files to port (~39k lines
with headers):

| C file | lines | Rust module |
| --- | ---: | --- |
| flame_quant.h | 14774 | `flame_quant` |
| set_get.c | 4618 | `set_get` (trim to used setters) |
| lame.c | 3409 | `lame` |
| psymodel.c | 2901 | `psymodel` |
| quantize.c | 2110 | `quantize` |
| include/lame.h | 1672 | `api` (public types) |
| util.c / util.h | 1590 / 811 | `util` |
| takehiro.c | 1550 | `takehiro` |
| newmdct.c | 1358 | `newmdct` |
| bitstream.c | 1196 | `bitstream` |
| quantize_pvt.c | 1183 | `quantize_pvt` |
| VbrTag.c | 852 | `vbr_tag` |
| gain_analysis.c | 851 | `gain_analysis` |
| encoder.c | 715 | `encoder` |
| tables.c | 622 | `tables` |
| fft.c | 414 | `fft` |
| presets.c | 421 | `presets` (trim) |
| version.c | 375 | `version` |
| reservoir.c | 293 | `reservoir` |
| headers (machine, lame_global_flags, l3side, encoder, quantize_pvt, psymodel, …) | ~2500 | `types` + per-module |

Excluded: `mpglib_interface.c` (decoder), `id3tag.c` (tags),
`vbrquantize.c` (VBR quantizer — FLAME is CBR-only; stub the call
sites with a typed error).

## Conventions (15y standards, adapted)

- **One Rust module per C file**, same base name. Traceability beats
  elegance during the port; cite `file.c:line` in comments where the
  translation is non-obvious (§5: comment the non-obvious only).
- **Faithful first, idiomatic second.** Floating-point evaluation
  order, `float` (f32) vs `double` (f64) choices, and integer
  widths are preserved exactly; a "cleanup" that changes rounding
  is a bug. `FLOAT`/`sample_t` = `f32`.
- **Nesting ≤ 2 (§4)** in new glue/API code. Inside ported
  algorithm bodies the C control flow is kept where restructuring
  could change decisions — noted conflict with §4, accepted for
  bit-exactness, revisited after parity is proven.
- **Types (§6):** no `unwrap()`/`expect()` in library code unless
  provably infallible with a comment; enums over loose ints at the
  public boundary; C structs become Rust structs with the same
  field names (snake_case) so cross-referencing stays mechanical.
- **Errors (§7):** `Result` with a typed `Error`; never swallow.
  C return-code paths map to `Err`, not to silent defaults.
- **Bounded loops (§8):** every ported loop keeps its C bound; any
  loop whose bound is data-driven gets an explicit cap + error.
- **No dead code:** trimmed C (VBR, decoder, ID3) is not ported at
  all rather than ported-and-unused. `cargo clippy -- -D warnings`
  and `cargo fmt --check` clean before any module is called done
  (§15 checklist).
- **Tests (§12):** characterization/golden tests first. Final gate:
  byte-identical MP3 vs C reference on `tests/golden/` corpus.
  Intermediate dumps from an instrumented C build bisect mismatches.
- **Git (§13/§14):** Conventional Commits; no push/publish without
  the owner's go-ahead.
- **Integration (§2):** encoder engines are inherently multi-variant
  → registry/strategy in bun-rusty-mp3; adding FLAME = one
  implementation + one registration line; existing rusty path and
  its tests untouched (§11: protect existing callers).

## Verification layers

1. Per-module unit tests where the C function is pure (tables, FFT,
   Huffman coding, bit writer).
2. Golden encode corpus (`tests/golden/manifest.json`): speech
   mono, Korva TTS mono, podcast stereo, chirp+noise stereo at
   48/64/80/96/128 kbps; SHA-256 of C reference output.
3. On mismatch: instrumented C build dumps per-frame scalefactors /
   MDCT / psy thresholds for a short clip; Rust debug dump compared
   frame by frame to find the first divergence.

## Phases

0. Scaffold + golden corpus. ✅
1. Types + leaf modules (util, tables, takehiro, fft, version,
   reservoir).
2. Filterbank/MDCT (newmdct) + psymodel + gain_analysis.
3. quantize_pvt + flame_quant + quantize.
4. bitstream + encoder + vbr_tag + lame/set_get/presets glue.
5. Bit-exact gate on golden corpus.
6. bun-rusty-mp3 integration (encoder registry, opt-in engine).
7. Benchmark + quality re-check + report.
