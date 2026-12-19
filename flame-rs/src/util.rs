//! Port of `libmp3lame/util.c` (+ declarations in `util.h`):
//! ATH/bark formulas, bitrate/sample-rate lookups, the resampling
//! `fill_buffer`, message reporting, CPU/vector-implementation
//! dispatch queries, `fast_log2`, and the `gfc` teardown helpers.
//! Copyright (c) 1999 Albert L Faber, (c) 2000-2005 Alexander
//! Leidinger; FLAME modifications 2026-12-04/05. LGPL-2.0-or-later,
//! same as the C source.
//!
//! Translation notes (PORTING.md: faithful first):
//! - Function names are identical to C, including the mixed-case
//!   ones (`FindNearestBitrate`, `ATHformula`, ...).
//! - `FLOAT` is `f32`, but C promotes to `double` wherever a
//!   `double` literal or libm function appears; those spots compute
//!   in `f64` here and truncate on assignment back to `FLOAT`,
//!   exactly as C does. Evaluation order is preserved as written.
//! - C `free()`/NULL becomes dropping/`None` on the owning fields
//!   from `types.rs`; allocation failure paths disappear because
//!   `Vec` allocation aborts instead of returning NULL.
//! - The vector-implementation table lists only tiers this build
//!   actually carries. The Rust port is scalar-only for now, so the
//!   table is empty (the C analogue is a build with no
//!   `HAVE_*_INTRINSICS`); `has_*` still answer the CPU question.
//!   Add a table entry when a SIMD kernel set lands.
//! - Varargs reporting becomes preformatted `&str` (the callback
//!   type `LameReportFunction` is `fn(&str)`).

#![allow(non_snake_case)]

use std::io::Write;
use std::sync::OnceLock;

use crate::api::LameReportFunction;
use crate::tables::{bitrate_table, full_bitrate_table, samplerate_table};
use crate::types::{
    sample_t, EncStateVar, LameInternalFlags, Max, Min, SessionConfig, VectorImpl, BPC, FLOAT,
    LOG10, LOG2, PI, RESAMPLE_FILTER_LENGTH, SAMPLES_PER_GRANULE, VECTOR_IMPL_AUTO,
    VECTOR_IMPL_NAME_MAX,
};

/// Port of `MIMETYPE_NONE` (id3tag.h), used by `free_id3tag`.
/// ID3 tagging itself is out of scope (PORTING.md).
pub const MIMETYPE_NONE: i32 = 0;

// ------------------------------------------------------------------
// Teardown helpers (util.c: free_id3tag .. freegfc)
// ------------------------------------------------------------------

/// Port of `free_id3tag()` (util.c): release the ID3 tag strings.
/// The `v2_head`/`v2_tail` frame list was dropped in the types
/// port along with the rest of the ID3 writer.
pub fn free_id3tag(gfc: &mut LameInternalFlags) {
    gfc.tag_spec.language[0] = 0;
    gfc.tag_spec.title = None;
    gfc.tag_spec.artist = None;
    gfc.tag_spec.album = None;
    gfc.tag_spec.comment = None;
    if gfc.tag_spec.albumart.is_some() {
        gfc.tag_spec.albumart = None;
        gfc.tag_spec.albumart_size = 0;
        gfc.tag_spec.albumart_mimetype = MIMETYPE_NONE;
    }
}

/// Port of `free_global_data()` (util.c, static): release the
/// psychoacoustic constant tables. The `s3` spreading-function
/// arrays are owned `Vec`s inside, so dropping `cd_psy` frees
/// them too.
fn free_global_data(gfc: &mut LameInternalFlags) {
    gfc.cd_psy = None;
}

/// Port of `free_init_state()` (util.c): release what a failed
/// `lame_init_params()` built, so the next call rebuilds it for
/// its own settings. The ID3 tag data and the `lame_init()`
/// buffers stay. (The `HAVE_MPG123` decoder handle is not ported;
/// decoding is out of scope.)
pub fn free_init_state(gfc: &mut LameInternalFlags) {
    free_global_data(gfc);
    gfc.iteration_init_init = 0;
    // C: free(bs.buf); bs.buf = NULL. `buf_size` is left stale in
    // C too; the bitstream init sets it again on reallocation.
    gfc.bs.buf = Vec::new();
}

/// Port of `freegfc()` (util.c): release every allocation owned by
/// the internal flags, then the flags themselves — hence the
/// `Box` by value, mirroring `free(gfc)`. C's NULL check has no
/// analogue; a `Box` is never null.
pub fn freegfc(mut gfc: Box<LameInternalFlags>) {
    // C: flame_free(gfc) — prints verbose stats, then frees the
    // lookahead state (drop of the owned Option<Box<..>>).
    crate::flame_quant::flame_free(&mut gfc);

    for filt in gfc.sv_enc.blackfilt.iter_mut() {
        *filt = None;
    }
    gfc.sv_enc.inbuf_old[0] = Vec::new();
    gfc.sv_enc.inbuf_old[1] = Vec::new();
    gfc.bs.buf = Vec::new();
    if !gfc.VBR_seek_table.bag.is_empty() {
        gfc.VBR_seek_table.bag = Vec::new();
        gfc.VBR_seek_table.size = 0;
    }
    gfc.ATH = None;
    gfc.sv_rpg.rgdata = None;
    gfc.sv_enc.in_buffer_0 = Vec::new();
    gfc.sv_enc.in_buffer_1 = Vec::new();
    free_id3tag(&mut gfc);
    // HAVE_MPG123 hip_decode_exit: decoder not ported.
    free_global_data(&mut gfc);
    // drop(gfc) == free(gfc)
}

// ------------------------------------------------------------------
// ATH and bark scale (util.c: ATHformula_GB, ATHformula, freq2bark)
// ------------------------------------------------------------------

/// Port of `ATHformula_GB()` (util.c, static): absolute threshold
/// of hearing in dB at frequency `f` Hz (Painter & Spanias,
/// modified by Gabriel Bouvigne). `f < -0.3` asks for the minimum
/// of the curve; `value` selects the high-frequency tail; `f` is
/// clamped to `[f_min, f_max]` kHz so the curve is flat outside.
fn ATHformula_GB(mut f: FLOAT, value: FLOAT, f_min: FLOAT, f_max: FLOAT) -> FLOAT {
    /* the following Hack allows to ask for the lowest value */
    if (f as f64) < -0.3 {
        f = 3410.0;
    }
    f /= 1000.0; /* convert to khz (C: f /= 1000, float division) */
    f = Max(f_min, f);
    f = Min(f_max, f);

    // C: pow/exp are double, literals are double, `ath` is FLOAT:
    // the whole expression is double, truncated on assignment.
    let fd = f as f64;
    let ath = 3.640 * fd.powf(-0.8) - 6.800 * (-0.6 * (fd - 3.4).powf(2.0)).exp()
        + 6.000 * (-0.15 * (fd - 8.7).powf(2.0)).exp()
        + (0.6 + 0.04 * value as f64) * 0.001 * fd.powf(4.0);
    ath as FLOAT
}

/// Port of `ATHformula()` (util.c): the absolute threshold of
/// hearing for the curve type configured in `cfg.ATHtype`.
pub fn ATHformula(cfg: &SessionConfig, freq: FLOAT) -> FLOAT {
    match cfg.ATHtype {
        0 => ATHformula_GB(freq, 9.0, 0.1, 24.0),
        // over sensitive, should probably be removed
        1 => ATHformula_GB(freq, -1.0, 0.1, 24.0),
        2 => ATHformula_GB(freq, 0.0, 0.1, 24.0),
        // modification of GB formula by Roel (C: FLOAT + int 6)
        3 => ATHformula_GB(freq, 1.0, 0.1, 24.0) + 6.0,
        4 => ATHformula_GB(freq, cfg.ATHcurve, 0.1, 24.0),
        5 => ATHformula_GB(freq, cfg.ATHcurve, 3.41, 16.1),
        _ => ATHformula_GB(freq, 0.0, 0.1, 24.0),
    }
}

/// Port of `freq2bark()` (util.c): convert a frequency in Hz to
/// the Bark scale (Zwicker's analytic approximation).
pub fn freq2bark(mut freq: FLOAT) -> FLOAT {
    /* input: freq in hz  output: barks */
    if freq < 0.0 {
        freq = 0.0;
    }
    // C: freq = freq * 0.001 -- double multiply, truncated to FLOAT.
    freq = (freq as f64 * 0.001) as FLOAT;
    // C: 13.0 * atan(.76 * freq) + 3.5 * atan(freq * freq / (7.5 * 7.5))
    // `freq * freq` is float arithmetic; the rest is double.
    let fd = freq as f64;
    (13.0 * (0.76 * fd).atan() + 3.5 * ((freq * freq) as f64 / (7.5 * 7.5)).atan()) as FLOAT
}

// ------------------------------------------------------------------
// Bitrate / sample-rate lookups (util.c)
// ------------------------------------------------------------------

/// Port of `FindNearestBitrate()` (util.c): the legal MP3 bitrate
/// (kbps) nearest to `b_rate` for MPEG `version` (1 = MPEG-1,
/// 0/2 = MPEG-2/2.5 rows of `bitrate_table`) at `samplerate` Hz.
pub fn FindNearestBitrate(b_rate: i32, mut version: i32, samplerate: i32) -> i32 {
    if samplerate < 16000 {
        version = 2;
    }
    let mut bitrate = bitrate_table[version as usize][1];
    /* the distances in double, which holds every difference of two
    ints exactly: b_rate is whatever the caller set */
    for &candidate in &bitrate_table[version as usize][2..=14] {
        if candidate > 0
            && (candidate as f64 - b_rate as f64).abs() < (bitrate as f64 - b_rate as f64).abs()
        {
            bitrate = candidate;
        }
    }
    bitrate
}

/// Port of `nearestBitrateFullIndex()` (util.c): index into
/// `full_bitrate_table` of the entry nearest to `bitrate` kbps,
/// for bitrate-based tuning tables.
pub fn nearestBitrateFullIndex(bitrate: i32) -> i32 {
    /* We assume specified bitrate will be 320kbps */
    let mut upper_range_kbps = full_bitrate_table[16];
    let mut upper_range = 16;
    let mut lower_range_kbps = full_bitrate_table[16];
    let mut lower_range = 16;

    /* Determine which significant bitrates the value specified
    falls between; if the loop ends without breaking then we
    were correct above that the value was 320. */
    for b in 0..16usize {
        if Max(bitrate, full_bitrate_table[b + 1]) != bitrate {
            upper_range_kbps = full_bitrate_table[b + 1];
            upper_range = (b + 1) as i32;
            lower_range_kbps = full_bitrate_table[b];
            lower_range = b as i32;
            break; /* We found upper range */
        }
    }

    /* Determine which range the value specified is closer to; the
    distances in double, which holds every difference of two
    ints exactly. */
    if (upper_range_kbps as f64 - bitrate as f64) > (bitrate as f64 - lower_range_kbps as f64) {
        return lower_range;
    }
    upper_range
}

/// The sample rates of MP3, in Hz, from the lowest to the highest
/// (`mp3_samplerates` in util.c).
const MP3_SAMPLERATES: [i32; 9] = [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000];

/// Port of `map2MP3Frequency()` (util.c): map a frequency to a
/// valid MP3 sample frequency (the lowest one not below `freq`,
/// capped at 48000).
pub fn map2MP3Frequency(freq: i32) -> i32 {
    for &rate in &MP3_SAMPLERATES[..MP3_SAMPLERATES.len() - 1] {
        if freq <= rate {
            return rate;
        }
    }
    MP3_SAMPLERATES[MP3_SAMPLERATES.len() - 1]
}

/// Port of `floorMP3Frequency()` (util.c): the highest MP3 sample
/// rate not above `freq`; 0 when `freq` is below the lowest one.
pub fn floorMP3Frequency(freq: i32) -> i32 {
    let mut i = MP3_SAMPLERATES.len();
    while i > 0 {
        i -= 1;
        if MP3_SAMPLERATES[i] <= freq {
            return MP3_SAMPLERATES[i];
        }
    }
    0
}

/// Port of `BitrateIndex()` (util.c): convert a bitrate in kbps to
/// its frame-header index for MPEG `version` at `samplerate` Hz;
/// -1 when the bitrate is not legal there.
pub fn BitrateIndex(b_rate: i32, mut version: i32, samplerate: i32) -> i32 {
    if samplerate < 16000 {
        version = 2;
    }
    for (i, &candidate) in bitrate_table[version as usize][..=14].iter().enumerate() {
        if candidate > 0 && candidate == b_rate {
            return i as i32;
        }
    }
    -1
}

/// Port of `SmpFrqIndex()` (util.c): convert a sample frequency in
/// Hz to its frame-header index, setting `version` to 1 for
/// MPEG-1 and 0 for MPEG-2/2.5; -1 (and version 0) when unknown.
pub fn SmpFrqIndex(sample_freq: i32, version: &mut i32) -> i32 {
    /* Rows 0, 1 and 2 of the table are MPEG-2, MPEG-1 and
    MPEG-2.5. The version bit is 0 for MPEG-2.5 too; the sample
    rate tells it apart. */
    for (row, rates) in samplerate_table[..3].iter().enumerate() {
        for (i, &rate) in rates[..3].iter().enumerate() {
            if rate == sample_freq {
                *version = if row == 1 { 1 } else { 0 };
                return i as i32;
            }
        }
    }
    *version = 0;
    -1
}

// ------------------------------------------------------------------
// Resampling input buffer (util.c: blackman, gcd,
// fill_buffer_resample, isResamplingNecessary, fill_buffer)
// ------------------------------------------------------------------

/// Port of `blackman()` (util.c, static inline): Blackman-windowed
/// sinc kernel of the resampling FIR filter.
fn blackman(mut x: FLOAT, fcn: FLOAT, l: i32) -> FLOAT {
    /* This algorithm from:
      SIGNAL PROCESSING ALGORITHMS IN FORTRAN AND C
      S.D. Stearns and R.A. David, Prentice-Hall, 1992
    */
    // C: FLOAT const wcn = (PI * fcn) -- double product, truncated.
    let wcn: FLOAT = (PI * fcn as f64) as FLOAT;

    x /= l as FLOAT;
    // C: if (x < 0) x = 0; if (x > 1) x = 1; (NaN passes through
    // both, as it does clamp).
    x = x.clamp(0.0, 1.0);
    // C: x2 = x - .5 -- double subtraction, truncated to FLOAT.
    let x2: FLOAT = (x as f64 - 0.5) as FLOAT;

    // C: bkwn = 0.42 - 0.5 * cos(2 * x * PI) + 0.08 * cos(4 * x * PI)
    // `2 * x` / `4 * x` are float arithmetic, the rest is double.
    let bkwn: FLOAT = (0.42 - 0.5 * ((2.0 * x) as f64 * PI).cos()
        + 0.08 * ((4.0 * x) as f64 * PI).cos()) as FLOAT;
    if (x2 as f64).abs() < 1e-9 {
        // C: return wcn / PI
        (wcn as f64 / PI) as FLOAT
    } else {
        // C: return (bkwn * sin(l * wcn * x2) / (PI * l * x2));
        // `l * wcn * x2` is float arithmetic, the rest is double.
        let s = ((l as FLOAT * wcn) * x2) as f64;
        (bkwn as f64 * s.sin() / (PI * l as f64 * x2 as f64)) as FLOAT
    }
}

/// Port of `gcd()` (util.c, static): greatest common divisor
/// (Euclid; joint work of Euclid and M. Hendry). Callers pass
/// positive sample rates.
fn gcd(i: i32, j: i32) -> i32 {
    if j != 0 {
        gcd(j, i % j)
    } else {
        i
    }
}

/// Port of `fill_buffer_resample()` (util.c, static): resample
/// `inbuf[..len]` into `outbuf`, producing up to `desired_len`
/// samples for channel `ch`; sets `num_used` to the input samples
/// consumed and returns the output samples produced.
///
/// The C signature takes `gfc` plus raw pointers; here the pieces
/// of encoder state it touches are passed separately because
/// `outbuf` is a slice of `sv_enc.mfbuf` (disjoint-field borrow).
/// The C allocation-failure return (-1 with ERRORF) has no
/// analogue: `Vec` allocation aborts on failure instead.
#[allow(clippy::too_many_arguments)]
fn fill_buffer_resample(
    cfg: &SessionConfig,
    fill_buffer_resample_init: &mut i32,
    itime: &mut [f64; 2],
    inbuf_old: &mut [Vec<sample_t>; 2],
    blackfilt: &mut [Option<Vec<sample_t>>; 2 * BPC + 1],
    outbuf: &mut [sample_t],
    desired_len: i32,
    inbuf: &[sample_t],
    len: i32,
    num_used: &mut i32,
    ch: usize,
) -> i32 {
    let resample_ratio = cfg.samplerate_in as f64 / cfg.samplerate_out as f64;
    let mut j: i32 = 0;
    /* number of convolution functions to pre-compute */
    let mut bpc = cfg.samplerate_out / gcd(cfg.samplerate_out, cfg.samplerate_in);
    if bpc > BPC as i32 {
        bpc = BPC as i32;
    }

    // C: intratio = (fabs(resample_ratio - floor(.5 + resample_ratio))
    //                < FLT_EPSILON);  -- double compare, FLOAT result
    let intratio: FLOAT =
        if (resample_ratio - (0.5 + resample_ratio).floor()).abs() < f32::EPSILON as f64 {
            1.0
        } else {
            0.0
        };
    // C: fcn = 1.00 / resample_ratio; if (fcn > 1.00) fcn = 1.00;
    let mut fcn: FLOAT = (1.00 / resample_ratio) as FLOAT;
    if (fcn as f64) > 1.00 {
        fcn = 1.0;
    }
    let mut filter_l = RESAMPLE_FILTER_LENGTH as i32; /* must be odd */
    filter_l += intratio as i32; /* unless resample_ratio=int, it must be even */

    let blacksize = filter_l + 1; /* size of data needed for FIR */

    if *fill_buffer_resample_init == 0 {
        inbuf_old[0] = vec![0.0; blacksize as usize];
        inbuf_old[1] = vec![0.0; blacksize as usize];
        for i in 0..=2 * bpc {
            blackfilt[i as usize] = Some(vec![0.0; blacksize as usize]);
        }
        itime[0] = 0.0;
        itime[1] = 0.0;

        /* precompute blackman filter coefficients */
        for j in 0..=2 * bpc {
            let mut sum: FLOAT = 0.0;
            // C: offset = (j - bpc) / (2. * bpc) -- double, truncated
            let offset: FLOAT = ((j - bpc) as f64 / (2.0 * bpc as f64)) as FLOAT;
            if let Some(filt) = &mut blackfilt[j as usize] {
                for i in 0..=filter_l {
                    filt[i as usize] = blackman(i as FLOAT - offset, fcn, filter_l);
                    sum += filt[i as usize];
                }
                for i in 0..=filter_l {
                    filt[i as usize] /= sum;
                }
            }
        }
        *fill_buffer_resample_init = 1;
    }

    /* time of j'th element in inbuf = itime + j/ifreq; */
    /* time of k'th element in outbuf   =  j/ofreq */
    let mut k: i32 = 0;
    while k < desired_len {
        let time0 = k as f64 * resample_ratio; /* time of k'th output sample */

        j = (time0 - itime[ch]).floor() as i32;

        /* check if we need more input data */
        if filter_l + j - filter_l / 2 >= len {
            break;
        }

        /* blackman filter.  by default, window centered at
        j+.5(filter_l%2) but we want a window centered at time0. */
        // C: offset = (time0 - itime[ch] - (j + .5 * (filter_l % 2)));
        // double expression, truncated to FLOAT.
        let offset: FLOAT = (time0 - itime[ch] - (j as f64 + 0.5 * (filter_l % 2) as f64)) as FLOAT;
        /* offset is bounded to [-0.5, +0.5) by construction (see the
        long comment in util.c), so joff always lands within
        blackfilt[0 .. 2*bpc]. Development-time check only. */
        debug_assert!((offset as f64).abs() <= 0.501);

        /* find the closest precomputed window for this offset: */
        // C: joff = floor((offset * 2 * bpc) + bpc + .5);
        // `offset * 2 * bpc + bpc` is float arithmetic, `+ .5`
        // promotes to double.
        let joff = (((offset * 2.0) * bpc as FLOAT + bpc as FLOAT) as f64 + 0.5).floor() as i32;

        // The init branch filled blackfilt[0..=2*bpc] and joff is in
        // that range, so this is always Some; C would deref NULL.
        let filt = match &blackfilt[joff as usize] {
            Some(filt) => filt,
            None => return -1,
        };
        let mut xvalue: FLOAT = 0.0;
        for i in 0..=filter_l {
            let j2 = i + j - filter_l / 2;
            debug_assert!(j2 < len);
            debug_assert!(j2 + blacksize >= 0);
            let y = if j2 < 0 {
                inbuf_old[ch][(blacksize + j2) as usize]
            } else {
                inbuf[j2 as usize]
            };
            xvalue += y * filt[i as usize];
        }
        outbuf[k as usize] = xvalue;
        k += 1;
    }

    /* k = number of samples added to outbuf */
    /* last k sample used data from [j-filter_l/2,j+filter_l-filter_l/2]  */

    /* how many samples of input data were used:  */
    *num_used = Min(len, filter_l + j - filter_l / 2);

    /* adjust our input time counter.  Increment by the number of
    samples used, then normalize so that next output sample is
    at time 0, next input buffer is at time itime[ch] */
    itime[ch] += *num_used as f64 - k as f64 * resample_ratio;

    /* save the last BLACKSIZE samples into the inbuf_old buffer */
    if *num_used >= blacksize {
        for i in 0..blacksize {
            inbuf_old[ch][i as usize] = inbuf[(*num_used + i - blacksize) as usize];
        }
    } else {
        /* shift in *num_used samples into inbuf_old  */
        let n_shift = blacksize - *num_used; /* number of samples to shift */

        /* shift n_shift samples by *num_used, to make room for the
        num_used new samples */
        for i in 0..n_shift {
            inbuf_old[ch][i as usize] = inbuf_old[ch][(i + *num_used) as usize];
        }

        /* shift in the *num_used samples */
        let mut j = 0;
        let mut i = n_shift;
        while i < blacksize {
            inbuf_old[ch][i as usize] = inbuf[j as usize];
            i += 1;
            j += 1;
        }
        debug_assert!(j == *num_used);
    }
    k /* return the number samples created at the new samplerate */
}

/// Port of `isResamplingNecessary()` (util.c).
pub fn isResamplingNecessary(cfg: &SessionConfig) -> i32 {
    if cfg.samplerate_in != cfg.samplerate_out {
        1
    } else {
        0
    }
}

/// Port of `fill_buffer()` (util.c): copy new samples from
/// `in_buffer` into `mfbuf`, resampling if necessary. `nsamples`
/// is the input length per channel; sets `n_in` (input samples
/// used) and `n_out` (samples copied into mfbuf). Returns 0, or
/// -1 on resampler failure.
///
/// C takes `sample_t *mfbuf[2]`; the only caller passes
/// `&esv->mfbuf[ch][esv->mf_start]` (lame.c), and writes land at
/// `mfbuf[ch][mf_size]`, so here the destination is
/// `gfc.sv_enc.mfbuf[ch][mf_start + mf_size..]` directly.
pub fn fill_buffer(
    gfc: &mut LameInternalFlags,
    in_buffer: [&[sample_t]; 2],
    nsamples: i32,
    n_in: &mut i32,
    n_out: &mut i32,
) -> i32 {
    let cfg = gfc.cfg;
    let mf_size = gfc.sv_enc.mf_size;
    let mf_start = gfc.sv_enc.mf_start;
    let framesize = SAMPLES_PER_GRANULE as i32 * cfg.mode_gr;
    let nch = cfg.channels_out;
    let offset = (mf_start + mf_size) as usize;

    /* copy in new samples into mfbuf, with resampling if necessary */
    if isResamplingNecessary(&cfg) != 0 {
        let mut nout;
        let mut ch = 0;
        loop {
            // Disjoint-field borrows: outbuf is a slice of mfbuf
            // while the resampler state lives beside it.
            let LameInternalFlags {
                sv_enc,
                fill_buffer_resample_init,
                ..
            } = &mut *gfc;
            let EncStateVar {
                mfbuf,
                inbuf_old,
                blackfilt,
                itime,
                ..
            } = sv_enc;
            nout = fill_buffer_resample(
                &cfg,
                fill_buffer_resample_init,
                itime,
                inbuf_old,
                blackfilt,
                &mut mfbuf[ch as usize][offset..],
                framesize,
                in_buffer[ch as usize],
                nsamples,
                n_in,
                ch as usize,
            );
            if nout < 0 {
                return -1;
            }
            ch += 1;
            if ch >= nch {
                break;
            }
        }
        *n_out = nout;
    } else {
        let nout = Min(framesize, nsamples);
        let mut ch = 0;
        loop {
            gfc.sv_enc.mfbuf[ch as usize][offset..offset + nout as usize]
                .copy_from_slice(&in_buffer[ch as usize][..nout as usize]);
            ch += 1;
            if ch >= nch {
                break;
            }
        }
        *n_out = nout;
        *n_in = nout;
    }
    0
}

// ------------------------------------------------------------------
// Message output (util.c). C is varargs/printf-based; here the
// caller formats and passes &str (LameReportFunction = fn(&str)).
// ------------------------------------------------------------------

/// Port of `lame_report_def()` (util.c): the default report
/// callback — write to stderr and flush (a debug function should
/// flush immediately). Matches `LameReportFunction`, so it can be
/// installed as a callback directly.
pub fn lame_report_def(msg: &str) {
    eprint!("{msg}");
    let _ = std::io::stderr().flush();
}

/// Port of `lame_report_fnc()` (util.c): call `print_f` if set.
pub fn lame_report_fnc(print_f: Option<LameReportFunction>, msg: &str) {
    if let Some(print_f) = print_f {
        print_f(msg);
    }
}

/// Port of `lame_debugf()` (util.c, `DEBUGF`): report through
/// `gfc.report_dbg` if both are set.
pub fn lame_debugf(gfc: Option<&LameInternalFlags>, msg: &str) {
    if let Some(gfc) = gfc {
        if let Some(report_dbg) = gfc.report_dbg {
            report_dbg(msg);
        }
    }
}

/// Port of `lame_msgf()` (util.c, `MSGF`): report through
/// `gfc.report_msg` if both are set.
pub fn lame_msgf(gfc: Option<&LameInternalFlags>, msg: &str) {
    if let Some(gfc) = gfc {
        if let Some(report_msg) = gfc.report_msg {
            report_msg(msg);
        }
    }
}

/// Port of `lame_errorf()` (util.c, `ERRORF`): report through
/// `gfc.report_err` if both are set.
pub fn lame_errorf(gfc: Option<&LameInternalFlags>, msg: &str) {
    if let Some(gfc) = gfc {
        if let Some(report_err) = gfc.report_err {
            report_err(msg);
        }
    }
}

// ------------------------------------------------------------------
// CPU feature detection (util.c: has_SSE2 .. has_NEON).
//
// Two separate questions (see util.c): may the compiler emit the
// instructions unconditionally (target baseline), and does the
// running CPU have them (runtime probe). Rust's std detection
// answers the second, including the OS register-state checks the
// C MSVC path does by hand; on x86-64 SSE2 and on AArch64 NEON
// are architectural, so the baseline answers directly.
// ------------------------------------------------------------------

/// Port of `has_SSE2()` (util.c): 1 if this CPU can run SSE2.
pub fn has_SSE2() -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        1 /* SSE2 is part of the x86-64 baseline */
    }
    #[cfg(target_arch = "x86")]
    {
        i32::from(std::arch::is_x86_feature_detected!("sse2"))
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        0 /* not an x86 target; the question does not arise */
    }
}

/// Port of `has_AVX2()` (util.c): 1 if this CPU (and OS) can run
/// AVX2.
pub fn has_AVX2() -> i32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        i32::from(std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        0
    }
}

/// Port of `has_AVX512()` (util.c): 1 if this CPU (and OS) can run
/// the AVX-512 tier, which needs all four subsets F/VL/BW/DQ.
/// (C returns 0 in builds without the AVX-512 routines compiled;
/// here the query is about the CPU, and `vector_impl_supported`
/// is what reports whether this build carries the tier.)
pub fn has_AVX512() -> i32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        i32::from(
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512dq"),
        )
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        0
    }
}

/// Port of `has_NEON()` (util.c): 1 if this CPU can run NEON.
/// Advanced SIMD is architectural on AArch64; on 32-bit ARM it is
/// a runtime question.
pub fn has_NEON() -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        1
    }
    #[cfg(target_arch = "arm")]
    {
        i32::from(std::arch::is_arm_feature_detected!("neon"))
    }
    #[cfg(not(any(target_arch = "arm", target_arch = "aarch64")))]
    {
        0 /* not an ARM target; the question does not arise */
    }
}

// ------------------------------------------------------------------
// Vector implementation table (util.c: vector_impl_table ..)
// ------------------------------------------------------------------

/// One row of `vector_impl_table` (util.c).
struct VectorImplEntry {
    name: &'static str,
    impl_: VectorImpl,
    available: fn() -> i32,
}

/// Port of `vector_impl_table` (util.c): the vector routine sets
/// of this build, in ascending capability order, so index
/// count-1 is the widest set and "the best available" is found
/// from the end. C compiles a row only when the matching
/// `HAVE_*_INTRINSICS` is defined; the Rust port carries no SIMD
/// kernel sets yet, so the table is empty and every encode runs
/// the scalar routines (`VECTOR_IMPL_NONE`). When a kernel set
/// lands, add its row here — e.g.
/// `{ name: "avx2", impl_: VectorImpl::VECTOR_IMPL_AVX2, available: has_AVX2 }`
/// — and the queries below pick it up unchanged.
static VECTOR_IMPL_TABLE: &[VectorImplEntry] = &[];

/// Every name LAME knows, on any architecture and in any
/// configuration (`vector_impl_known_names` in util.c), so an
/// error can distinguish "not compiled into this build" from a
/// typo.
static VECTOR_IMPL_KNOWN_NAMES: [&str; 4] = ["sse2", "avx2", "avx512", "neon"];

/// Port of `name_equals()` (util.c, static): exact match within
/// the `VECTOR_IMPL_NAME_MAX` bound, with C string semantics —
/// comparison stops at the first difference or at a terminator,
/// and neither side is read past its own end.
fn name_equals(name: &str, known: &str) -> bool {
    let name = name.as_bytes();
    let known = known.as_bytes();
    for i in 0..VECTOR_IMPL_NAME_MAX {
        let a = name.get(i).copied().unwrap_or(0);
        let b = known.get(i).copied().unwrap_or(0);
        if a != b {
            return false;
        }
        if a == 0 {
            return true;
        }
    }
    true
}

/// Port of `vector_impl_known()` (util.c): whether LAME knows the
/// name at all, whatever this build compiled. `None` is C's NULL.
pub fn vector_impl_known(name: Option<&str>) -> i32 {
    let name = match name {
        Some(name) => name,
        None => return 0,
    };
    for known in VECTOR_IMPL_KNOWN_NAMES {
        if name_equals(name, known) {
            return 1;
        }
    }
    0
}

/// Port of `vector_impl_count()` (util.c): the number of vector
/// routine sets this build carries (the C sentinel row is not a
/// set and is not counted; here there is no sentinel).
pub fn vector_impl_count() -> i32 {
    VECTOR_IMPL_TABLE.len() as i32
}

/// Port of `vector_impl_name_at()` (util.c): the name of the set
/// at `index`, or `None` (C NULL) when out of range.
pub fn vector_impl_name_at(index: i32) -> Option<&'static str> {
    if index < 0 || index >= vector_impl_count() {
        return None;
    }
    Some(VECTOR_IMPL_TABLE[index as usize].name)
}

/// Port of `vector_impl_from_name()` (util.c): 1 and `impl_` set
/// when the name is one this build carries, 0 otherwise.
pub fn vector_impl_from_name(name: Option<&str>, impl_: &mut VectorImpl) -> i32 {
    let name = match name {
        Some(name) => name,
        None => return 0,
    };
    for entry in VECTOR_IMPL_TABLE {
        if name_equals(name, entry.name) {
            *impl_ = entry.impl_;
            return 1;
        }
    }
    0
}

/// Port of `vector_impl_supported()` (util.c): whether the
/// processor running this can execute that set.
/// `VECTOR_IMPL_NONE` is the scalar code, which every machine
/// can run; a tier this build does not carry is not supported.
pub fn vector_impl_supported(impl_: VectorImpl) -> i32 {
    if impl_ == VectorImpl::VECTOR_IMPL_NONE {
        return 1;
    }
    for entry in VECTOR_IMPL_TABLE {
        if entry.impl_ == impl_ {
            return i32::from((entry.available)() != 0);
        }
    }
    0
}

/// Port of `vector_impl_init()` (util.c): decide, once, which set
/// this instance runs. `request` is `VECTOR_IMPL_AUTO` or a
/// `VectorImpl` value that was checked when it was selected. With
/// AUTO the result is the widest set of the machine that the
/// `CPU_features` bits (already masked by the legacy enable
/// flags) still allow.
pub fn vector_impl_init(gfc: &mut LameInternalFlags, request: i32) {
    if request != VECTOR_IMPL_AUTO {
        // C casts the int straight to vector_impl_t; values are
        // the discriminants from types.rs. Anything else is a
        // caller bug (C would store it and match no tier); fall
        // back to scalar rather than invent a tier.
        gfc.vector_impl = match request {
            1 => VectorImpl::VECTOR_IMPL_SSE2,
            2 => VectorImpl::VECTOR_IMPL_AVX2,
            3 => VectorImpl::VECTOR_IMPL_AVX512,
            4 => VectorImpl::VECTOR_IMPL_NEON,
            _ => VectorImpl::VECTOR_IMPL_NONE,
        };
        return;
    }
    gfc.vector_impl = VectorImpl::VECTOR_IMPL_NONE;
    /* Walk down from the widest: the first the machine offers wins. */
    for entry in VECTOR_IMPL_TABLE.iter().rev() {
        let offered = match entry.impl_ {
            VectorImpl::VECTOR_IMPL_AVX512 => gfc.CPU_features.AVX512,
            VectorImpl::VECTOR_IMPL_AVX2 => gfc.CPU_features.AVX2,
            VectorImpl::VECTOR_IMPL_SSE2 => gfc.CPU_features.SSE2,
            VectorImpl::VECTOR_IMPL_NEON => gfc.CPU_features.NEON,
            VectorImpl::VECTOR_IMPL_NONE => false,
        };
        if offered {
            gfc.vector_impl = entry.impl_;
            return;
        }
    }
}

/// Port of `vector_implementation()` (util.c): the set this
/// instance runs.
pub fn vector_implementation(gfc: &LameInternalFlags) -> VectorImpl {
    gfc.vector_impl
}

/// Port of `vector_impl_name()` (util.c): the identifier name of
/// a set this build carries, `"none"` for scalar (and for a tier
/// this build does not carry).
pub fn vector_impl_name(impl_: VectorImpl) -> &'static str {
    for entry in VECTOR_IMPL_TABLE {
        if entry.impl_ == impl_ {
            return entry.name;
        }
    }
    "none"
}

/// Port of `display_name()` (util.c, static): upper-case `name`
/// into `buf`, NUL-terminated, returning how many characters were
/// written — never more than `buf.len() - 1`. (C assumes
/// `size >= 1`; an empty `buf` writes nothing here.)
fn display_name(name: &str, buf: &mut [u8]) -> usize {
    let bytes = name.as_bytes();
    let mut i = 0;
    while i + 1 < buf.len() && i < bytes.len() && bytes[i] != 0 {
        buf[i] = bytes[i].to_ascii_uppercase();
        i += 1;
    }
    if i < buf.len() {
        buf[i] = 0;
    }
    i
}

/// Port of `vector_impl_display()` (util.c): the display form of
/// a set — the identifier in uppercase, written into `buf`
/// (NUL-terminated) and returned as a string slice. Empty when
/// `name` is `None` or `buf` is empty. Names are ASCII
/// identifiers; a non-UTF-8 result also yields empty.
pub fn vector_impl_display<'a>(name: Option<&str>, buf: &'a mut [u8]) -> &'a str {
    let name = match name {
        Some(name) => name,
        None => return "",
    };
    if buf.is_empty() {
        return "";
    }
    let len = display_name(name, buf);
    std::str::from_utf8(&buf[..len]).unwrap_or("")
}

/// Port of `vector_impl_available_list()` (util.c): the sets of
/// this build that the processor can also run, in display form,
/// in table order, separated by commas, written into `buf`
/// (NUL-terminated) and returned as a string slice. Empty when
/// there are none, which is a normal result. Each entry is added
/// whole or not at all: a truncated instruction-set name would
/// read as a different one.
pub fn vector_impl_available_list(buf: &mut [u8]) -> &str {
    if buf.is_empty() {
        return "";
    }
    buf[0] = 0;
    let mut used = 0usize; /* characters written, terminator excluded */
    for entry in VECTOR_IMPL_TABLE {
        if vector_impl_supported(entry.impl_) == 0 {
            continue;
        }
        let sep = if used > 0 { 2 } else { 0 };
        let mut disp = [0u8; VECTOR_IMPL_NAME_MAX];
        let len = display_name(entry.name, &mut disp);
        if used + sep + len + 1 > buf.len() {
            break;
        }
        if sep > 0 {
            buf[used] = b',';
            buf[used + 1] = b' ';
            used += sep;
        }
        buf[used..used + len].copy_from_slice(&disp[..len]);
        used += len;
        buf[used] = 0;
    }
    std::str::from_utf8(&buf[..used]).unwrap_or("")
}

/// Port of `disable_FPE()` (util.c): a no-op. The C body only
/// adjusts floating-point exception trapping on specific systems,
/// and its `ABORTFP` debug variant (trap on invalid/divide-by-
/// zero/overflow) is not ported; Rust neither traps FP exceptions
/// nor needs them disabled.
pub fn disable_FPE() {}

// ------------------------------------------------------------------
// Fast log approximation (util.c, USE_FAST_LOG branch; the
// reference build defines USE_FAST_LOG). Maximum absolute error
// for log10 is around 1e-6; relative error can be high when x is
// almost 1. Result at x = 1 is exact.
// ------------------------------------------------------------------

/// Port of `LOG2_SIZE` (util.c).
const LOG2_SIZE: usize = 512;
/// Port of `LOG2_SIZE_L2` (util.c).
const LOG2_SIZE_L2: u32 = 9;

const _: () = assert!((1 << LOG2_SIZE_L2) == LOG2_SIZE);

/// Port of the static `log_table` (util.c): log2 over [1, 2) at
/// `LOG2_SIZE + 1` points. C fills it in `init_log_table()` behind
/// a static flag; here a `OnceLock` computes the identical values
/// on first use, so `fast_log2` is safe even if the init call was
/// skipped (a superset of the C contract).
static LOG_TABLE: OnceLock<[f32; LOG2_SIZE + 1]> = OnceLock::new();

fn log_table() -> &'static [f32; LOG2_SIZE + 1] {
    LOG_TABLE.get_or_init(|| {
        let mut table = [0.0f32; LOG2_SIZE + 1];
        for (j, slot) in table.iter_mut().enumerate() {
            // C: log_table[j] = log(1.0f + j / (ieee754_float32_t) LOG2_SIZE)
            //                   / log(2.0f);
            // The argument arithmetic is float; log and the division
            // are double; the result truncates to float.
            *slot = (((1.0f32 + j as f32 / LOG2_SIZE as f32) as f64).ln() / (2.0f32 as f64).ln())
                as f32;
        }
        table
    })
}

/// Port of `init_log_table()` (util.c): build the `fast_log2`
/// table. Idempotent; also happens lazily on first `fast_log2`.
pub fn init_log_table() {
    let _ = log_table();
}

/// Port of `fast_log2()` (util.c): approximate log2 of a positive
/// float by exponent extraction plus linear interpolation in
/// `log_table`. All arithmetic is `f32`, in C's order.
pub fn fast_log2(x: f32) -> f32 {
    let table = log_table();
    // C reads the bits through a union { float f; int i; }.
    let i = x.to_bits() as i32;
    let mut mantisse = i & 0x7f_ffff;
    let mut log2val: f32 = (((i >> 23) & 0xff) - 0x7f) as f32;
    let mut partial: f32 = (mantisse & ((1 << (23 - LOG2_SIZE_L2)) - 1)) as f32;
    partial *= 1.0f32 / (1 << (23 - LOG2_SIZE_L2)) as f32;

    mantisse >>= 23 - LOG2_SIZE_L2;

    /* without interpolation the results are not good */
    log2val +=
        table[mantisse as usize] * (1.0f32 - partial) + table[mantisse as usize + 1] * partial;

    log2val
}

/// Port of the `FAST_LOG10(x)` macro (util.h, USE_FAST_LOG):
/// `fast_log2(x) * (LOG2 / LOG10)`, computed in `f64` as C does
/// (the macro's result type follows the assignment context;
/// callers assigning to `FLOAT` truncate).
pub fn fast_log10(x: f32) -> f64 {
    fast_log2(x) as f64 * (LOG2 / LOG10)
}

/// Port of the `FAST_LOG10_X(x, y)` macro (util.h, USE_FAST_LOG):
/// `fast_log2(x) * (LOG2 / LOG10 * y)`, in `f64`.
pub fn fast_log10_x(x: f32, y: f64) -> f64 {
    fast_log2(x) as f64 * (LOG2 / LOG10 * y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_with_ath(ath_type: i32, ath_curve: f32) -> SessionConfig {
        SessionConfig {
            ATHtype: ath_type,
            ATHcurve: ath_curve,
            ..SessionConfig::default()
        }
    }

    #[test]
    fn fast_log2_exact_at_powers_of_two() {
        init_log_table();
        assert_eq!(fast_log2(1.0), 0.0);
        assert_eq!(fast_log2(2.0), 1.0);
        assert_eq!(fast_log2(0.5), -1.0);
        assert_eq!(fast_log2(1024.0), 10.0);
        assert_eq!(fast_log2(1.0 / 1024.0), -10.0);
    }

    #[test]
    fn fast_log2_close_to_true_log2() {
        // Sweep mantissas and exponents; the 512-entry interpolated
        // table is good to well under 1e-4 absolute (util.c claims
        // ~1e-6 for log10, i.e. ~3e-6 for log2; assert with slack
        // for libm differences in the table build).
        let mut max_err = 0.0f64;
        for e in -20..=20 {
            for m in 0..256 {
                let x = (1.0f32 + m as f32 / 256.0) * (2.0f32).powi(e);
                let err = (fast_log2(x) as f64 - (x as f64).log2()).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(max_err < 1e-4, "max_err = {max_err}");
        // Spot values.
        assert!((fast_log2(3.0) as f64 - 3.0f64.log2()).abs() < 1e-5);
        assert!((fast_log10(1000.0) - 3.0).abs() < 1e-5);
        assert!((fast_log10_x(100.0, 10.0) - 20.0).abs() < 1e-4);
    }

    #[test]
    fn freq2bark_known_values() {
        assert_eq!(freq2bark(0.0), 0.0);
        assert_eq!(freq2bark(-100.0), 0.0);
        // 13*atan(0.76) + 3.5*atan(1/56.25) = 8.5105... bark at 1 kHz.
        let expect_1k = 13.0 * (0.76f64).atan() + 3.5 * (1.0f64 / 56.25).atan();
        assert!((freq2bark(1000.0) as f64 - expect_1k).abs() < 1e-5);
        // Monotonic and in the usual range at the top of the band.
        assert!(freq2bark(100.0) < freq2bark(1000.0));
        assert!(freq2bark(1000.0) < freq2bark(10000.0));
        assert!(freq2bark(20000.0) > 24.0 && freq2bark(20000.0) < 26.0);
    }

    #[test]
    fn ath_formula_minimum_and_types() {
        let cfg0 = cfg_with_ath(0, 0.0);
        // f = -1 asks for the curve minimum (evaluated at 3410 Hz).
        assert_eq!(ATHformula(&cfg0, -1.0), ATHformula(&cfg0, 3410.0));
        let min_db = ATHformula(&cfg0, -1.0);
        assert!(min_db > -6.0 && min_db < -4.5, "min_db = {min_db}");
        // Threshold rises steeply at low frequencies.
        assert!(ATHformula(&cfg0, 100.0) > ATHformula(&cfg0, 1000.0));
        assert!(ATHformula(&cfg0, 1000.0) > min_db);
        // Type 3 is the GB curve (value 1) shifted up 6 dB; type 4
        // with ATHcurve = 1 is the same curve unshifted.
        let cfg3 = cfg_with_ath(3, 0.0);
        let cfg4 = cfg_with_ath(4, 1.0);
        let diff = ATHformula(&cfg3, 4000.0) - ATHformula(&cfg4, 4000.0);
        assert!((diff - 6.0).abs() < 1e-5, "diff = {diff}");
        // Unknown type falls back to value 0, like type 2.
        let cfg2 = cfg_with_ath(2, 0.0);
        let cfg9 = cfg_with_ath(9, 0.0);
        assert_eq!(ATHformula(&cfg9, 8000.0), ATHformula(&cfg2, 8000.0));
        // Flat outside the clamped range (type 5: 3.41..16.1 kHz).
        let cfg5 = cfg_with_ath(5, 0.0);
        assert_eq!(ATHformula(&cfg5, 100.0), ATHformula(&cfg5, 3410.0));
        assert_eq!(ATHformula(&cfg5, 20000.0), ATHformula(&cfg5, 16100.0));
    }

    #[test]
    fn bitrate_and_samplerate_lookups() {
        assert_eq!(FindNearestBitrate(128, 1, 44100), 128);
        assert_eq!(FindNearestBitrate(100, 1, 44100), 96);
        assert_eq!(FindNearestBitrate(8, 0, 22050), 8);
        // samplerate < 16000 forces the MPEG-2.5 row (max 64).
        assert_eq!(FindNearestBitrate(128, 1, 8000), 64);

        assert_eq!(BitrateIndex(128, 1, 44100), 9);
        assert_eq!(BitrateIndex(32, 1, 44100), 1);
        assert_eq!(BitrateIndex(100, 1, 44100), -1);
        assert_eq!(BitrateIndex(64, 1, 8000), 8);

        let mut version = -7;
        assert_eq!(SmpFrqIndex(44100, &mut version), 0);
        assert_eq!(version, 1);
        assert_eq!(SmpFrqIndex(22050, &mut version), 0);
        assert_eq!(version, 0);
        assert_eq!(SmpFrqIndex(8000, &mut version), 2);
        assert_eq!(SmpFrqIndex(12345, &mut version), -1);
        assert_eq!(version, 0);

        assert_eq!(map2MP3Frequency(44000), 44100);
        assert_eq!(map2MP3Frequency(44100), 44100);
        assert_eq!(map2MP3Frequency(96000), 48000);
        assert_eq!(map2MP3Frequency(100), 8000);
        assert_eq!(floorMP3Frequency(44000), 32000);
        assert_eq!(floorMP3Frequency(44100), 44100);
        assert_eq!(floorMP3Frequency(7999), 0);

        // full_bitrate_table: 96 is index 9, 112 index 10.
        assert_eq!(nearestBitrateFullIndex(96), 9);
        assert_eq!(nearestBitrateFullIndex(100), 9);
        assert_eq!(nearestBitrateFullIndex(108), 10);
        assert_eq!(nearestBitrateFullIndex(320), 16);
        assert_eq!(nearestBitrateFullIndex(8), 0);
    }

    #[test]
    fn gcd_and_blackman() {
        assert_eq!(gcd(44100, 48000), 300);
        assert_eq!(gcd(48000, 44100), 300);
        assert_eq!(gcd(7, 7), 7);
        // Kernel centre (x = l/2 -> x2 = 0) returns wcn / PI = fcn.
        let centre = blackman(15.5, 0.91875, 31);
        assert!((centre - 0.91875).abs() < 1e-6, "centre = {centre}");
        // Symmetric around the centre.
        let a = blackman(10.25, 0.91875, 31);
        let b = blackman(20.75, 0.91875, 31);
        assert!((a - b).abs() < 1e-6, "a = {a}, b = {b}");
    }

    #[test]
    fn vector_impl_scalar_build() {
        // This build carries no SIMD tiers (see VECTOR_IMPL_TABLE).
        assert_eq!(vector_impl_count(), 0);
        assert_eq!(vector_impl_name_at(0), None);
        assert_eq!(vector_impl_known(Some("sse2")), 1);
        assert_eq!(vector_impl_known(Some("avx512")), 1);
        assert_eq!(vector_impl_known(Some("bogus")), 0);
        assert_eq!(vector_impl_known(None), 0);
        assert_eq!(vector_impl_supported(VectorImpl::VECTOR_IMPL_NONE), 1);
        assert_eq!(vector_impl_supported(VectorImpl::VECTOR_IMPL_AVX2), 0);
        assert_eq!(vector_impl_name(VectorImpl::VECTOR_IMPL_NONE), "none");
        let mut impl_ = VectorImpl::VECTOR_IMPL_NONE;
        assert_eq!(vector_impl_from_name(Some("avx2"), &mut impl_), 0);

        let mut buf = [0u8; 64];
        assert_eq!(vector_impl_display(Some("avx2"), &mut buf), "AVX2");
        assert_eq!(buf[4], 0);
        assert_eq!(vector_impl_display(None, &mut buf), "");
        assert_eq!(vector_impl_available_list(&mut buf), "");

        // AUTO on a scalar build always resolves to NONE, whatever
        // the CPU feature bits say; a forced request is stored.
        let mut gfc = LameInternalFlags::default();
        gfc.CPU_features.AVX2 = true;
        vector_impl_init(&mut gfc, VECTOR_IMPL_AUTO);
        assert_eq!(vector_implementation(&gfc), VectorImpl::VECTOR_IMPL_NONE);
        vector_impl_init(&mut gfc, VectorImpl::VECTOR_IMPL_AVX2 as i32);
        assert_eq!(vector_implementation(&gfc), VectorImpl::VECTOR_IMPL_AVX2);
    }

    #[test]
    fn fill_buffer_no_resample_copies() {
        let mut gfc = LameInternalFlags::default();
        gfc.cfg.samplerate_in = 44100;
        gfc.cfg.samplerate_out = 44100;
        gfc.cfg.channels_out = 1;
        gfc.cfg.mode_gr = 2;
        assert_eq!(isResamplingNecessary(&gfc.cfg), 0);

        let input: Vec<sample_t> = (0..2000).map(|i| i as sample_t).collect();
        let (mut n_in, mut n_out) = (0, 0);
        let rc = fill_buffer(&mut gfc, [&input, &input], 2000, &mut n_in, &mut n_out);
        assert_eq!(rc, 0);
        // framesize = 576 * mode_gr = 1152 caps the copy.
        assert_eq!(n_out, 1152);
        assert_eq!(n_in, 1152);
        assert_eq!(gfc.sv_enc.mfbuf[0][0], 0.0);
        assert_eq!(gfc.sv_enc.mfbuf[0][1151], 1151.0);
    }

    #[test]
    fn fill_buffer_resamples_48k_to_44k1() {
        let mut gfc = LameInternalFlags::default();
        gfc.cfg.samplerate_in = 48000;
        gfc.cfg.samplerate_out = 44100;
        gfc.cfg.channels_out = 1;
        gfc.cfg.mode_gr = 2;
        assert_eq!(isResamplingNecessary(&gfc.cfg), 1);

        // Constant input resamples to (nearly) the same constant
        // once the FIR window is full of it.
        let input = vec![1000.0 as sample_t; 8192];
        let (mut n_in, mut n_out) = (0, 0);
        let rc = fill_buffer(&mut gfc, [&input, &input], 8192, &mut n_in, &mut n_out);
        assert_eq!(rc, 0);
        assert_eq!(n_out, 1152);
        assert!(n_in > 1152 && n_in <= 8192, "n_in = {n_in}");
        assert_eq!(gfc.fill_buffer_resample_init, 1);
        for (i, &v) in gfc.sv_enc.mfbuf[0][64..1152].iter().enumerate() {
            assert!((v - 1000.0).abs() < 1.0, "mfbuf[{}] = {v}", i + 64);
        }
    }
}
