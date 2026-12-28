# Performance

Measured numbers for `bun-rusty-mp3`. Nothing here is a claim
from a README — every number below was measured on this machine with
`bench/bench.mjs` (encode) or the test suite (quality). Re-run them
yourself: `bun bench/bench.mjs`, `node bench/bench.mjs`, `npm test`.

## v0.4.0 (rusty_mp3 1.8.1) — 2026-12-28

Rebase from 1.7.0 (upstream 1.7.1 NEON/simd128 kernels,
byte-identical; 1.8.0 faster decode + encoder output/quality
changed, upstream PEAQ +0.15 avg at CBR 96; 1.8.1 NEON long-block
transform). Measured on this x86-64 VM vs the 1.7.0 build (10 s
music-like material, 44.1 kHz, median of 5): encode ~**1.05×**
across mono 64k (36→33–37 ms), stereo 128k (70→64–66 ms),
stereo 320k (69→65 ms), VBR q4 stereo (55→50–51 ms) and mono
(30→28–29 ms); decode unchanged within noise (14→13–14 ms) —
upstream's large decode gains are aarch64/wasm, x86-64 ~same by
their own numbers. Encoder output bytes change at every setting
(CBR sizes identical; VBR q4 output ~3% smaller on this material:
stereo 268,836→261,591 bytes, mono 138,393→133,453). Decoder
output is byte-identical to 1.7.0 (verified by decoding a
1.7.0-encoded file with both builds, same sha256). Round-trip RMS
error at stereo 128k on the same material: 0.0252 → 0.0249.
Encoder/decoder delay unchanged (528/529, round trip 1057).

Bench (`bench/bench.mjs`, 10 s, 44.1 kHz, 128 kbps, median of 3):

| Case | Bun 1.4.4 | Node 24.22.1 | lamejs (Bun / Node) |
| --- | --- | --- | --- |
| stereo, chirp + noise | 75 ms (134×) | 80 ms (125×) | 718 / 1007 ms |
| stereo, sine 440/880 Hz | 53 ms (187×) | 53 ms (188×) | 315 / 409 ms |
| mono, sine 440 Hz | 27 ms (365×) | 27 ms (364×) | 166 / 324 ms |
| decode, 10 s stereo | 15 ms (678×) | 13 ms (790×) | — |

Speedup over lamejs: **5.9–9.6×** (Bun), **7.7–12.6×** (Node).
Absolute ms move with shared-VM load; the old-vs-new ratios above
were measured back-to-back on the same VM.

## v0.3.0 (rusty_mp3 1.7.0) — 2026-12-21

Rebase from 1.2.5 measured on this VM (30 s
material, median of 3, both builds rebuilt the same way): mono 64k
encode **1.26×**, stereo 320k **1.38×**, decode **1.09×** faster
than 1.2.5. Output bytes change vs 1.2.5 (upstream 1.5.0
masking/~17 kHz cutoff at 128k, 1.6.0 deterministic math + CBR
streaming instead of banking until flush, 1.7.0 content-sized
VBR). White-noise round-trip RMS at 128k is 0.106 (was 0.062 on
1.2.5; lamejs 0.124).

Bench (`bench/bench.mjs`, 10 s, 44.1 kHz, 128 kbps, median of 3,
quiet VM load ~0.1–0.3):

| Case | Bun 1.4.4 | Node 24.22.1 | lamejs (Bun / Node) |
| --- | --- | --- | --- |
| stereo, chirp + noise | 76 ms (132×) | 76 ms (132×) | 694 / 921 ms |
| stereo, sine 440/880 Hz | 56 ms (179×) | 56 ms (179×) | 346 / 551 ms |
| mono, sine 440 Hz | 30 ms (333×) | 28 ms (351×) | 170 / 322 ms |
| decode, 10 s stereo | 17 ms (599×) | 15 ms (672×) | — |

Speedup over lamejs: **5.7–9.1×** (Bun), **9.9–12.2×** (Node).

The optional `flame` engine (since v0.2.1) encodes at ~15–35×
realtime on this VM after its optimization pass (boxed lookahead
ring + runtime AVX2/AVX-512 dispatch, byte-identical output);
quality vs rusty at low CBR is in the README engine section.

## v0.1.3 (rusty_mp3 1.2.5) — 2026-12-13

Same-day back-to-back re-run against 1.2.2, quiet VM (load 0.1–1.6;
the 1.2.2 run below was measured minutes earlier on the same VM, so
the two columns are directly comparable — unlike the 0.1.2 table,
taken under load 2.8–4.3). **Encode output is byte-identical to
1.2.2** (deterministic A/B probe, 6 cases, same lengths and sha256
— see hashes below). Encode is **1.34–1.42× faster than 1.2.2**,
matching upstream's 1.43× claim within measurement conditions.
Decode is unchanged within noise (see the 60 s probe).

### Bun 1.4.4 — encode, 1.2.2 vs 1.2.5 (median of 3 runs)

| Case | 1.2.2 | 1.2.5 | Speedup |
| --- | --- | --- | --- |
| stereo, chirp + noise | 122 ms (82× realtime) | 86 ms (117×) | 1.42× |
| stereo, sine 440/880 Hz | 107 ms (94×) | 79 ms (127×) | 1.35× |
| mono, sine 440 Hz | 89 ms (112×) | 66 ms (151×) | 1.34× |

### Node 24.22.1 — encode, 1.2.2 vs 1.2.5

| Case | 1.2.2 | 1.2.5 | Speedup |
| --- | --- | --- | --- |
| stereo, chirp + noise | 123 ms (82× realtime) | 88 ms (114×) | 1.39× |
| stereo, sine 440/880 Hz | 108 ms (93×) | 77 ms (129×) | 1.39× |
| mono, sine 440 Hz | 90 ms (112×) | 66 ms (151×) | 1.35× |

### Decode speed

10 s stereo bench case: Bun 16.5 ms (605×) → 15.6 ms (643×);
Node 13.0 ms (769×) → 16.4 ms (608×). That 10 s case is ~15 ms of
work, so a single number is noise — a focused 60 s decode probe
(15 repetitions, median) was run on both versions with the same
input file: Bun 95.7 ms → 93.2 ms (round 1) / 92.5 ms (round 2);
Node 96.4 ms → 107.8 ms (round 1) / 97.5 ms (round 2). Ranges
overlap heavily (89–117 ms); pooled, decode is flat. Upstream's
1.12× decode claim was measured on a 60-minute stream on a
dedicated core and does not reproduce on this shared VM — reported
as-is, not as a speedup.

### Byte-identical encode (A/B probe, 6 cases, 10 s, 44.1 kHz)

Same length and sha256 under 1.2.2 and 1.2.5 (probe run twice on
1.2.2 — deterministic — then once on 1.2.5):

| Case | Length | sha256 |
| --- | --- | --- |
| stereo sine 440/880, 128k CBR | 160545 | `0f62acf357de7df205929a96b739d1cd093229e2b45f5923c3547f64429ad405` |
| stereo chirp/noise, 128k CBR | 160545 | `6d0ffde8215c7659c32d47f262a2b684518a8e55fe8f15dea35934265664589a` |
| mono sine 440, 128k CBR | 160545 | `13b89b5ceed32e1112a90666d72821e1571d90e77580358773b90349a6a315b8` |
| stereo sine 440/880, 320k CBR | 401940 | `606fbec98180a04f4e2daa8117a7931c4e245dc98ead1ea023b72ed87b2df3f4` |
| mono sine 440, 320k CBR | 401940 | `5b1182e611707c4969995783ae905ef718e8c7f68be972c9aa15b70d3ddd0360` |
| stereo sine 440/880, VBR q2 | 235809 | `0ba51ca427036b03af672f2534cf8cc905c38cae0d667372a1be77b1d5a27c79` |

## v0.1.2 (rusty_mp3 1.2.2) — 2026-11-24

Third of three runs, after the VM load fell (load average 2.8 at
run start; runs 1–2 were taken at load 4.3 and swing wildly — e.g.
Bun stereo sine 291 / 479 / 163 ms across the three runs). The
relative speedups are stable across runs; the absolute ms are
inflated by the loaded VM, so compare speedups, not ms, against
the v0.1.0 baseline below. **Encode output is byte-identical to
1.0.6** (deterministic A/B probe, 6 cases, same lengths and hashes)
— `src/encode/` is unchanged upstream — so any ms difference is
machine load, not the codec. Decode improved: 461→590× (Bun),
600→624× (Node).

### Bun 1.4.4

| Case | bun-rusty-mp3 | lamejs | Speedup |
| --- | --- | --- | --- |
| stereo, chirp + noise | 195 ms (51× realtime) | 1142 ms (9×) | 5.86× |
| stereo, sine 440/880 Hz | 163 ms (61×) | 523 ms (19×) | 3.21× |
| mono, sine 440 Hz | 127 ms (79×) | 308 ms (32×) | 2.42× |

### Node 24.22.1

| Case | bun-rusty-mp3 | lamejs | Speedup |
| --- | --- | --- | --- |
| stereo, chirp + noise | 187 ms (53× realtime) | 1491 ms (7×) | 7.97× |
| stereo, sine 440/880 Hz | 170 ms (59×) | 668 ms (15×) | 3.93× |
| mono, sine 440 Hz | 125 ms (80×) | 580 ms (17×) | 4.63× |

### Decode speed (ours only — lamejs has no decoder)

| Case | Bun | Node |
| --- | --- | --- |
| decode 10 s stereo | 17 ms (590× realtime) | 16 ms (624× realtime) |

## v0.1.0 baseline (rusty_mp3 1.0.6) — 2026-11-15

Kept for comparison; same method, quieter VM.

## Method

- **Machine:** this project's Linux x64 VM, shared 1.5 CPU, 6 GB RAM.
- **Build:** portable prebuilt (`npm run build` — `opt-level = 3`,
  `lto = "fat"`, no `target-cpu=native`). rusty_mp3 runtime-dispatches
  AVX/NEON itself.
- **Input:** 10 s of PCM, 44.1 kHz, 128 kbps CBR, encoded in
  1152-sample blocks via `encodeBuffer()` + `flush()` (the lamejs
  usage pattern), median of 3 runs. The same loop drives lamejs.
- **Runtimes:** Bun 1.4.4 and Node 24.22.1, both on the same VM.

## Encode speed vs @breezystack/lamejs 1.2.7

### Bun 1.4.4

| Case | bun-rusty-mp3 | lamejs | Speedup |
| --- | --- | --- | --- |
| stereo, chirp + noise | 147 ms (68× realtime) | 848 ms (12×) | 5.75× |
| stereo, sine 440/880 Hz | 129 ms (77×) | 401 ms (25×) | 3.10× |
| mono, sine 440 Hz | 102 ms (98×) | 208 ms (48×) | 2.04× |

### Node 24.22.1

| Case | bun-rusty-mp3 | lamejs | Speedup |
| --- | --- | --- | --- |
| stereo, chirp + noise | 145 ms (69× realtime) | 1098 ms (9×) | 7.59× |
| stereo, sine 440/880 Hz | 131 ms (76×) | 662 ms (15×) | 5.05× |
| mono, sine 440 Hz | 105 ms (95×) | 390 ms (26×) | 3.72× |

### Decode speed (ours only — lamejs has no decoder)

| Case | Bun | Node |
| --- | --- | --- |
| decode 10 s stereo | 22 ms (461× realtime) | 17 ms (600× realtime) |

## What the numbers mean (and don't mean)

- **Speedup is 2–8×, not 100×.** lamejs is a well-optimised pure-JS
  LAME port and is already fast — fastest on pure tones (2–3.7×),
  slowest on complex signals (5.8–7.6×). The crate's "120× realtime"
  is an absolute throughput claim; ours measures 68–98× on this
  shared VM, in the same ballpark. The *relative* speedup over lamejs
  is the number that matters for a drop-in replacement, and it is
  2–8×.
- **Output sizes match:** 10 s stereo 128 kbps is 160,545 bytes
  (ours) vs 160,496 bytes (lamejs) — the difference is the Xing tag
  frame and padding, not a bitrate difference.
- **Reservoir mode costs nothing measurable here:** the 128 kbps CBR
  runs above use the reservoir path (frames banked until `flush()`),
  and still hit 68–98× realtime including the flush assembly.

## Quality (round-trip RMS error vs the original, 44.1 kHz, 128 kbps)

RMS error is computed sample-by-sample after trimming the codec
delay (1057 samples for our decoder; 1105 for lamejs output, which
has no Xing tag). Full scale = 1.0.

| Signal | bun-rusty-mp3 | lamejs | Notes |
| --- | --- | --- | --- |
| sine 440 Hz, mono | **0.00006** | — | essentially transparent |
| sine 440/880 Hz, stereo | 0.0002 / 0.0002 | 0.0194 (left) | ours is cleaner on tones |
| chirp 100 Hz–10 kHz, mono, 192 kbps | < 0.03 | — | |
| white noise, mono | **0.062** | 0.124 | noise is the hardest MP3 signal |
| white noise, stereo (one channel) | 0.171 | 0.176 | = mono noise at 64 kbps (0.173) — a per-channel-bitrate effect, not a stereo bug |
| white noise, stereo, 256 kbps | 0.062 | — | 128 kbps/channel restores mono quality |

External validation: ffmpeg 8.1.2 decodes our MP3 to the original PCM
(gapless trim applied by ffmpeg from the Xing tag) with RMS error
< 0.01 for tones and 0.062 for noise; `ffprobe` reports
`mp3, 44100 Hz, 2 channels, ~1.0 s` as expected. The interop tests in
`test/interop.test.mjs` assert all of this.

## Quality vs the crate's own claims

rusty_mp3's README reports PEAQ ODG differences vs LAME of +0.304
@96k, +0.225 @128k, +0.091 @160k, +0.084 @192k (positive = LAME
better) — measurably behind LAME at low bitrates, within ~0.1 ODG at
≥ 160 kbps. Our RMS numbers are consistent with that: tones are
transparent, noise (the worst case) is about 2× closer than lamejs
at 128 kbps, and the gap closes with bitrate. We did not run PEAQ
ourselves; the RMS figures above are the measured substitute.
