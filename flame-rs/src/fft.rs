//! Port of `libmp3lame/fft.c` (with `fft.h` and the scalar parts of
//! `fft_pvt.h`): the fast Hartley transform used by the
//! psychoacoustic model, plus the long/short block wrappers that
//! window, permute and run the first radix-4 butterfly stage.
//!
//! Skipped SIMD variants (scalar path only, per PORTING.md):
//! `fht_NEON` and `fht_rev4` (fft.c, ARM NEON), the NEON paired
//! butterflies in `fft_long` (fft.c, aarch64), and `fht_SSE2`
//! (vector/xmm_quantize_sub.c, selected in `init_fft` via
//! `vector_implementation`). `init_fft` therefore always selects
//! the scalar [`fht`]. The NEON/SSE2 forms are decision-identical
//! in C; the scalar form is the reference the golden corpus was
//! captured against on x86-64 without SSE2 selection differences
//! in the transform itself.
//!
//! Original FFT/FHT routines: Copyright 1988, 1993 Ron Mayer;
//! Copyright (c) 1999-2000 Takehiro Tominaga. FLAME modifications
//! 2026-12-11/16 (NEON paths, skipped here). LGPL-2.0-or-later,
//! same as LAME/FLAME.

use crate::types::{
    costab, sample_t, BLKSIZE_s, LameInternalFlags, PsyConst, BLKSIZE, FLOAT, PI,
    SAMPLES_PER_GRANULE, SQRT2,
};

/// Port of `fht_pass_head()` (fft_pvt.h): the radix-4 butterflies at
/// offset 0 and at offset `kx` of every block of one pass, the part
/// of the pass that needs no rotation.
///
/// `fn_end` is the C `fn` end pointer expressed as an offset into
/// `fz` (the transform length). The `SQRT2` products are computed
/// in `f64` and rounded to [`FLOAT`] on assignment, exactly as C
/// (`SQRT2` is the double `M_SQRT2`, the destination is `float`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fht_pass_head(
    fz: &mut [FLOAT],
    fn_end: usize,
    k1: usize,
    k2: usize,
    k3: usize,
    k4: usize,
    kx: usize,
) {
    let mut fi = 0usize;
    let mut gi = fi + kx;

    loop {
        let mut f1 = fz[fi] - fz[fi + k1];
        let mut f0 = fz[fi] + fz[fi + k1];
        let mut f3 = fz[fi + k2] - fz[fi + k3];
        let mut f2 = fz[fi + k2] + fz[fi + k3];
        fz[fi + k2] = f0 - f2;
        fz[fi] = f0 + f2;
        fz[fi + k3] = f1 - f3;
        fz[fi + k1] = f1 + f3;
        f1 = fz[gi] - fz[gi + k1];
        f0 = fz[gi] + fz[gi + k1];
        f3 = (SQRT2 * fz[gi + k3] as f64) as FLOAT;
        f2 = (SQRT2 * fz[gi + k2] as f64) as FLOAT;
        fz[gi + k2] = f0 - f2;
        fz[gi] = f0 + f2;
        fz[gi + k3] = f1 - f3;
        fz[gi + k1] = f1 + f3;
        gi += k4;
        fi += k4;
        if fi >= fn_end {
            break;
        }
    }
}

/// Port of `fht()` (fft.c, scalar form): in-place split-radix fast
/// Hartley transform of the remaining passes, after the caller has
/// permuted the input and run the first radix-4 stage
/// ([`butterfly4`]).
///
/// Callers pass half the transform length in `n` (fft.c doubles it
/// on entry); `fz` must hold at least `2 * n` elements. `static` in
/// C; exposed here so [`init_fft`] can store it in
/// `gfc.fft_fht` and tests can call it directly. All arithmetic is
/// [`FLOAT`] (f32), in the C evaluation order.
pub fn fht(fz: &mut [FLOAT], n: i32) {
    // C: const FLOAT *tri = costab; advanced by 2 each pass.
    let mut tri = 0usize;
    let mut k4 = 4usize;
    // C: n <<= 1; /* callers pass half the transform length */
    let n = (n << 1) as usize;
    // C: fn = fz + n; expressed as an end offset.
    let fn_end = n;

    loop {
        let kx = k4 >> 1;
        let k1 = k4;
        let k2 = k4 << 1;
        let k3 = k2 + k1;
        k4 = k2 << 1;
        fht_pass_head(fz, fn_end, k1, k2, k3, k4, kx);
        let mut c1 = costab[tri];
        let mut s1 = costab[tri + 1];
        for i in 1..kx {
            let mut c2 = 1.0 - (2.0 * s1) * s1;
            let s2 = (2.0 * s1) * c1;
            // C: fi = fz + i; gi = fz + k1 - i; both step by k4.
            let mut fi = i;
            let mut gi = k1 - i;
            loop {
                let mut b = s2 * fz[fi + k1] - c2 * fz[gi + k1];
                let mut a = c2 * fz[fi + k1] + s2 * fz[gi + k1];
                let f1 = fz[fi] - a;
                let f0 = fz[fi] + a;
                let g1 = fz[gi] - b;
                let g0 = fz[gi] + b;
                b = s2 * fz[fi + k3] - c2 * fz[gi + k3];
                a = c2 * fz[fi + k3] + s2 * fz[gi + k3];
                let f3 = fz[fi + k2] - a;
                let f2 = fz[fi + k2] + a;
                let g3 = fz[gi + k2] - b;
                let g2 = fz[gi + k2] + b;
                b = s1 * f2 - c1 * g3;
                a = c1 * f2 + s1 * g3;
                fz[fi + k2] = f0 - a;
                fz[fi] = f0 + a;
                fz[gi + k3] = g1 - b;
                fz[gi + k1] = g1 + b;
                b = c1 * g2 - s1 * f3;
                a = s1 * g2 + c1 * f3;
                fz[gi + k2] = g0 - a;
                fz[gi] = g0 + a;
                fz[fi + k3] = f1 - b;
                fz[fi + k1] = f1 + b;
                gi += k4;
                fi += k4;
                if fi >= fn_end {
                    break;
                }
            }
            c2 = c1;
            c1 = c2 * costab[tri] - s1 * costab[tri + 1];
            s1 = c2 * costab[tri + 1] + s1 * costab[tri];
        }
        tri += 2;
        if k4 >= n {
            break;
        }
    }
}

/// Port of `rv_tbl` (fft.c): bit-reversal permutation table for the
/// first butterfly stage.
#[allow(non_upper_case_globals)]
const rv_tbl: [u8; 128] = [
    0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0, 0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0,
    0x08, 0x88, 0x48, 0xc8, 0x28, 0xa8, 0x68, 0xe8, 0x18, 0x98, 0x58, 0xd8, 0x38, 0xb8, 0x78, 0xf8,
    0x04, 0x84, 0x44, 0xc4, 0x24, 0xa4, 0x64, 0xe4, 0x14, 0x94, 0x54, 0xd4, 0x34, 0xb4, 0x74, 0xf4,
    0x0c, 0x8c, 0x4c, 0xcc, 0x2c, 0xac, 0x6c, 0xec, 0x1c, 0x9c, 0x5c, 0xdc, 0x3c, 0xbc, 0x7c, 0xfc,
    0x02, 0x82, 0x42, 0xc2, 0x22, 0xa2, 0x62, 0xe2, 0x12, 0x92, 0x52, 0xd2, 0x32, 0xb2, 0x72, 0xf2,
    0x0a, 0x8a, 0x4a, 0xca, 0x2a, 0xaa, 0x6a, 0xea, 0x1a, 0x9a, 0x5a, 0xda, 0x3a, 0xba, 0x7a, 0xfa,
    0x06, 0x86, 0x46, 0xc6, 0x26, 0xa6, 0x66, 0xe6, 0x16, 0x96, 0x56, 0xd6, 0x36, 0xb6, 0x76, 0xf6,
    0x0e, 0x8e, 0x4e, 0xce, 0x2e, 0xae, 0x6e, 0xee, 0x1e, 0x9e, 0x5e, 0xde, 0x3e, 0xbe, 0x7e, 0xfe,
];

/// Port of `butterfly4()` (fft.c): the first radix-4 butterfly of
/// the transform, on four windowed input samples. `x` receives the
/// four outputs in `x[0..4]`.
fn butterfly4(x: &mut [FLOAT], a: FLOAT, b: FLOAT, c: FLOAT, d: FLOAT) {
    let f1 = a - b;
    let f0 = a + b;
    let f3 = c - d;
    let f2 = c + d;

    x[0] = f0 + f2;
    x[2] = f0 - f2;
    x[1] = f1 + f3;
    x[3] = f1 - f3;
}

/// Port of `fft_short()` (fft.c, fft.h): windowed Hartley transform
/// of the three short sub-blocks of channel `chn`, into
/// `x_real[3][BLKSIZE_s]`.
///
/// `buffer[chn]` must hold at least
/// `SAMPLES_PER_GRANULE + BLKSIZE_s` samples (the C code reads
/// `buffer[chn] + 576 + 255` at most); shorter slices panic on
/// indexing where C would read out of bounds. If `gfc.cd_psy` is
/// `None` (C would dereference NULL; [`init_fft`] allocates it)
/// the window is recomputed locally with the identical formula,
/// and if `gfc.fft_fht` is `None` the scalar [`fht`] is used, so
/// the result is the same as after `init_fft`.
pub fn fft_short(
    gfc: &LameInternalFlags,
    x_real: &mut [[FLOAT; BLKSIZE_s]; 3],
    chn: i32,
    buffer: &[&[sample_t]; 2],
) {
    match &gfc.cd_psy {
        Some(cd_psy) => fft_short_windowed(gfc, &cd_psy.window_s, x_real, chn, buffer),
        None => {
            let window_s = compute_window_s();
            fft_short_windowed(gfc, &window_s, x_real, chn, buffer)
        }
    }
}

/// Body of [`fft_short`] with the window already resolved; the C
/// original reads `gfc->cd_psy->window_s` inline.
fn fft_short_windowed(
    gfc: &LameInternalFlags,
    w: &[FLOAT; BLKSIZE_s / 2],
    x_real: &mut [[FLOAT; BLKSIZE_s]; 3],
    chn: i32,
    buffer: &[&[sample_t]; 2],
) {
    // C: gfc->fft_fht, set by init_fft(); scalar fht if unset.
    let fft_fht = gfc.fft_fht.unwrap_or(fht);

    for (b, x_row) in x_real.iter_mut().enumerate() {
        // C: FLOAT *x = &x_real[b][BLKSIZE_s / 2]; x -= 4 per step,
        // ending back at the row base for the fft_fht call.
        let mut x = BLKSIZE_s / 2;
        let k = (SAMPLES_PER_GRANULE / 3) * (b + 1);
        // C: sample_t const *const s = buffer[chn] + k;
        let s = &buffer[chn as usize][k..];
        // C: j = BLKSIZE_s / 8 - 1; do { ... } while (--j >= 0);
        for j in (0..BLKSIZE_s / 8).rev() {
            let i = rv_tbl[j << 2] as usize;
            x -= 4;
            butterfly4(
                &mut x_row[x..],
                w[i] * s[i],
                w[0x7f - i] * s[i + 0x80],
                w[i + 0x40] * s[i + 0x40],
                w[0x3f - i] * s[i + 0xc0],
            );
            butterfly4(
                &mut x_row[x + BLKSIZE_s / 2..],
                w[i + 0x01] * s[i + 0x01],
                w[0x7e - i] * s[i + 0x81],
                w[i + 0x41] * s[i + 0x41],
                w[0x3e - i] * s[i + 0xc1],
            );
        }

        fft_fht(x_row, (BLKSIZE_s / 2) as i32); /* fht() takes half the length */
    }
}

/// Port of `fft_long()` (fft.c, fft.h): windowed Hartley transform
/// of one long block of channel `chn`, into `x[BLKSIZE]`.
///
/// `buffer[chn]` must hold at least `BLKSIZE` samples; shorter
/// slices panic on indexing where C would read out of bounds. The
/// `cd_psy`/`fft_fht` fallback behaviour matches [`fft_short`].
/// The aarch64 NEON paired-butterfly form in fft.c is skipped;
/// this is the scalar form.
pub fn fft_long(
    gfc: &LameInternalFlags,
    x: &mut [FLOAT; BLKSIZE],
    chn: i32,
    buffer: &[&[sample_t]; 2],
) {
    match &gfc.cd_psy {
        Some(cd_psy) => fft_long_windowed(gfc, &cd_psy.window, x, chn, buffer),
        None => {
            let window = compute_window();
            fft_long_windowed(gfc, &window, x, chn, buffer)
        }
    }
}

/// Body of [`fft_long`] with the window already resolved; the C
/// original reads `gfc->cd_psy->window` inline.
fn fft_long_windowed(
    gfc: &LameInternalFlags,
    w: &[FLOAT; BLKSIZE],
    x: &mut [FLOAT; BLKSIZE],
    chn: i32,
    buffer: &[&[sample_t]; 2],
) {
    // C: sample_t const *const s = buffer[chn];
    let s = buffer[chn as usize];
    // C: int jj = BLKSIZE / 8 - 1; x += BLKSIZE / 2; then x -= 4
    // per step, ending back at the base for the fft_fht call.
    let mut x_off = BLKSIZE / 2;
    // C: do { ... } while (--jj >= 0);
    for jj in (0..BLKSIZE / 8).rev() {
        let i = rv_tbl[jj] as usize;
        x_off -= 4;
        butterfly4(
            &mut x[x_off..],
            w[i] * s[i],
            w[i + 0x200] * s[i + 0x200],
            w[i + 0x100] * s[i + 0x100],
            w[i + 0x300] * s[i + 0x300],
        );
        butterfly4(
            &mut x[x_off + BLKSIZE / 2..],
            w[i + 0x001] * s[i + 0x001],
            w[i + 0x201] * s[i + 0x201],
            w[i + 0x101] * s[i + 0x101],
            w[i + 0x301] * s[i + 0x301],
        );
    }

    // C: gfc->fft_fht(x, BLKSIZE / 2); scalar fht if unset.
    let fft_fht = gfc.fft_fht.unwrap_or(fht);
    fft_fht(x, (BLKSIZE / 2) as i32); /* fht() takes half the length */
}

/// The long-block Blackman window loop of `init_fft()` (fft.c),
/// factored out so [`fft_long`] can recompute it when `cd_psy` is
/// unset. Computed in `f64`, rounded to [`FLOAT`] per element,
/// exactly as C.
fn compute_window() -> [FLOAT; BLKSIZE] {
    let mut window = [0.0; BLKSIZE];
    for (i, slot) in window.iter_mut().enumerate() {
        // blackman window
        *slot = (0.42 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / BLKSIZE as f64).cos()
            + 0.08 * (4.0 * PI * (i as f64 + 0.5) / BLKSIZE as f64).cos()) as FLOAT;
    }
    window
}

/// The short-block Hann window loop of `init_fft()` (fft.c),
/// factored out so [`fft_short`] can recompute it when `cd_psy`
/// is unset. Only the first half is stored; `fft_short` mirrors
/// it. Computed in `f64`, rounded to [`FLOAT`] per element,
/// exactly as C.
fn compute_window_s() -> [FLOAT; BLKSIZE_s / 2] {
    let mut window_s = [0.0; BLKSIZE_s / 2];
    for (i, slot) in window_s.iter_mut().enumerate() {
        *slot = (0.5 * (1.0 - (2.0 * PI * (i as f64 + 0.5) / BLKSIZE_s as f64).cos())) as FLOAT;
    }
    window_s
}

/// Port of `init_fft()` (fft.c, fft.h): build the analysis windows
/// and select the transform implementation.
///
/// Two windows, because the psychoacoustic model analyzes at two
/// time resolutions: a Blackman window over the long block, and a
/// Hann window over each short sub-block.
///
/// Deviations from C: `cd_psy` is allocated if `None` (C assumes
/// the caller allocated it), and the transform selection always
/// picks the scalar [`fht`] — the NEON (`fht_NEON`) and SSE2
/// (`fht_SSE2`, via `vector_implementation`) selections are
/// skipped with the SIMD paths.
pub fn init_fft(gfc: &mut LameInternalFlags) {
    // The type of window used here will make no real difference, but
    // in the interest of merging nspsytune stuff - switch to blackman window
    let cd_psy = gfc
        .cd_psy
        .get_or_insert_with(|| Box::new(PsyConst::default()));
    cd_psy.window = compute_window();
    cd_psy.window_s = compute_window_s();

    gfc.fft_fht = Some(fht);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random signal in [-1, 1).
    fn test_signal(n: usize, seed: u32) -> Vec<FLOAT> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 8) as FLOAT / (1u32 << 24) as FLOAT * 2.0 - 1.0
            })
            .collect()
    }

    /// Naive discrete Hartley transform in f64:
    /// H[k] = sum_n x[n] * (cos(2*pi*k*n/N) + sin(2*pi*k*n/N)).
    fn naive_dht(x: &[FLOAT]) -> Vec<f64> {
        let n = x.len();
        (0..n)
            .map(|k| {
                (0..n)
                    .map(|m| {
                        let angle = 2.0 * std::f64::consts::PI * (k * m) as f64 / n as f64;
                        x[m] as f64 * (angle.cos() + angle.sin())
                    })
                    .sum()
            })
            .collect()
    }

    fn assert_close(actual: &[FLOAT], expected: &[f64], tol: f64) {
        assert_eq!(actual.len(), expected.len());
        for (k, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a as f64 - e).abs() <= tol,
                "bin {k}: got {a}, expected {e}"
            );
        }
    }

    #[test]
    fn fft_long_unit_window_matches_naive_dht() {
        let signal = test_signal(BLKSIZE, 0x1234_5678);
        let mut gfc = LameInternalFlags::default();
        init_fft(&mut gfc);
        // Unit window: fft_long must then be the plain DHT.
        gfc.cd_psy.as_mut().unwrap().window = [1.0; BLKSIZE];

        let mut x = [0.0; BLKSIZE];
        let empty: &[sample_t] = &[];
        fft_long(&gfc, &mut x, 0, &[&signal, empty]);

        assert_close(&x, &naive_dht(&signal), 1e-3);
    }

    #[test]
    fn fft_long_energy_preservation() {
        // Parseval for the unnormalized DHT: sum H^2 = N * sum x^2.
        let signal = test_signal(BLKSIZE, 0x0bad_f00d);
        let mut gfc = LameInternalFlags::default();
        init_fft(&mut gfc);
        gfc.cd_psy.as_mut().unwrap().window = [1.0; BLKSIZE];

        let mut x = [0.0; BLKSIZE];
        let empty: &[sample_t] = &[];
        fft_long(&gfc, &mut x, 0, &[&signal, empty]);

        let in_energy: f64 = signal.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let out_energy: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let expected = BLKSIZE as f64 * in_energy;
        assert!(
            (out_energy - expected).abs() <= 1e-4 * expected,
            "out {out_energy}, expected {expected}"
        );
    }

    #[test]
    fn fft_short_unit_window_matches_naive_dht() {
        // buffer must cover SAMPLES_PER_GRANULE + BLKSIZE_s samples.
        let signal = test_signal(SAMPLES_PER_GRANULE + BLKSIZE_s, 0xfeed_face);
        let mut gfc = LameInternalFlags::default();
        init_fft(&mut gfc);
        gfc.cd_psy.as_mut().unwrap().window_s = [1.0; BLKSIZE_s / 2];

        let mut x_real = [[0.0; BLKSIZE_s]; 3];
        let empty: &[sample_t] = &[];
        fft_short(&gfc, &mut x_real, 0, &[&signal, empty]);

        for (b, row) in x_real.iter().enumerate() {
            let k = (SAMPLES_PER_GRANULE / 3) * (b + 1);
            assert_close(row, &naive_dht(&signal[k..k + BLKSIZE_s]), 1e-3);
        }
    }

    #[test]
    fn fht_zero_and_linearity() {
        let mut zeros = [0.0; BLKSIZE];
        fht(&mut zeros, (BLKSIZE / 2) as i32);
        assert!(zeros.iter().all(|&v| v == 0.0));

        let a = test_signal(BLKSIZE, 0x1111_2222);
        let b = test_signal(BLKSIZE, 0x3333_4444);
        let mut fa: Vec<FLOAT> = a.clone();
        let mut fb: Vec<FLOAT> = b.clone();
        let mut fab: Vec<FLOAT> = a.iter().zip(&b).map(|(u, v)| u + v).collect();
        fht(&mut fa, (BLKSIZE / 2) as i32);
        fht(&mut fb, (BLKSIZE / 2) as i32);
        fht(&mut fab, (BLKSIZE / 2) as i32);
        for k in 0..BLKSIZE {
            assert!((fab[k] - (fa[k] + fb[k])).abs() <= 1e-4, "bin {k}");
        }
    }

    #[test]
    fn init_fft_windows_and_selection() {
        let mut gfc = LameInternalFlags::default();
        assert!(gfc.cd_psy.is_none());
        init_fft(&mut gfc);

        let cd_psy = gfc.cd_psy.as_ref().unwrap();
        // Blackman window: near zero at the edges, peak ~1.0 centre.
        assert!(cd_psy.window[0].abs() < 0.01);
        assert!(cd_psy.window[BLKSIZE - 1].abs() < 0.01);
        let peak = cd_psy.window.iter().fold(0.0f32, |m, &v| m.max(v));
        assert!((peak - 1.0).abs() < 0.01, "peak {peak}");
        // Spot-check the exact C formula at one index.
        let i = 100usize;
        let expected = (0.42 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / BLKSIZE as f64).cos()
            + 0.08 * (4.0 * PI * (i as f64 + 0.5) / BLKSIZE as f64).cos())
            as FLOAT;
        assert_eq!(cd_psy.window[i], expected);

        // Hann half-window: rises from ~0 to ~1.
        assert!(cd_psy.window_s[0].abs() < 0.01);
        assert!((cd_psy.window_s[BLKSIZE_s / 2 - 1] - 1.0).abs() < 0.01);

        // Scalar fht selected: present, and behaves like fht.
        let fft_fht = gfc.fft_fht.unwrap();
        let mut via_ptr = test_signal(BLKSIZE, 0x9999_0000);
        let mut direct = via_ptr.clone();
        fft_fht(&mut via_ptr, (BLKSIZE / 2) as i32);
        fht(&mut direct, (BLKSIZE / 2) as i32);
        assert_eq!(via_ptr, direct);
    }

    #[test]
    fn fft_long_without_init_fft_matches_initialized() {
        // The cd_psy/fft_fht fallback must give identical output.
        let signal = test_signal(BLKSIZE, 0x5555_aaaa);
        let empty: &[sample_t] = &[];

        let mut gfc_init = LameInternalFlags::default();
        init_fft(&mut gfc_init);
        let mut x_init = [0.0; BLKSIZE];
        fft_long(&gfc_init, &mut x_init, 0, &[&signal, empty]);

        let gfc_bare = LameInternalFlags::default();
        let mut x_bare = [0.0; BLKSIZE];
        fft_long(&gfc_bare, &mut x_bare, 0, &[&signal, empty]);

        assert_eq!(x_init, x_bare);
    }
}
