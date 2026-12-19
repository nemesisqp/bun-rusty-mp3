//! Port of `libmp3lame/psymodel.c` (with `psymodel.h`): the
//! psychoacoustic model. For each granule it computes how much
//! quantization noise each scalefactor band can contain before a
//! listener hears it (masking thresholds), decides long vs short
//! blocks from attack detection, and estimates perceptual entropy.
//! Despite the name, [`L3psycho_anal_vbr`] is used for CBR, ABR
//! and VBR; its results describe the *previous* granule, because a
//! block type is known only after the next granule is analyzed.
//!
//! FLAME modifications present in this file and ported here: the
//! `mld_scale` BMLD multiplier and the frequency-relaxed `msfix`
//! (`msfix_hi_hz`) in `vbrpsy_compute_MS_thresholds`, the
//! branchless mono near-mask lookup in `vbrpsy_mask_add_near`,
//! `psy_fast_log10f` in the PE calculation, and the FLAME PE
//! shortcut in [`L3psycho_anal_vbr`] (perceptual entropy zeroed
//! when FLAME is enabled outside joint-stereo mode selection).
//! (`hf_masking_cap` lives in the quantizer, not in this file.)
//!
//! Skipped SIMD variants (scalar path only, per PORTING.md): all
//! ARM NEON forms guarded by `PSY_NEON` — the vectorized
//! `psycho_loudness_approx`, `calc_energy`, `ms_from_lr`,
//! `power_spectrum`, total-energy and attack-detection loops, the
//! NEON branch of `vbrpsy_mask_add_near`, and the whole
//! 4-channel `vbrpsy_compute_masking_l_4ch` /
//! 3-subblock `vbrpsy_compute_masking_s_3sb` masking
//! convolutions (with their `vbrpsy_mask_add_far_v4` /
//! `vbrpsy_mask_add_near_v4` helpers). The scalar
//! `vbrpsy_compute_masking_l` / `vbrpsy_compute_masking_s` loops
//! run per channel/sub-block instead, exactly as the non-NEON C
//! build does; the NEON forms are decision-identical in C.
//!
//! Deviations forced by the already-ported types: the analysis
//! plotting writes (`plt->energy`/`energy_save`, `plt->ers`/
//! `ers_save`, `plt->pe`) are skipped because `PlottingData` is
//! still an opaque empty struct in `api.rs`; only the presence of
//! `plt` is preserved, since it gates the FLAME PE shortcut.
//! `gfc.cd_psy` / `gfc.ATH` being `None` is a NULL dereference in
//! C; here [`L3psycho_anal_vbr`] returns early without `cd_psy`
//! and treats a missing `ATH` as all-zero tables, and
//! [`psymodel_init`] allocates `ATH` if absent and returns -1
//! without `internal_flags`. `init_s3_values` cannot fail (the
//! `Vec` allocation is infallible from the caller's view), so it
//! always returns 0. `gd.l_to_s` is a clone of `gd.l` where C
//! `memcpy` shares the `s3` pointer; the contents are identical.
//!
//! Original: Copyright (c) 1999-2000 Mark Taylor, 2001-2002
//! Naoki Shibata, 2000-2003 Takehiro Tominaga, 2000-2012 Robert
//! Hegemann, 2000-2005 Gabriel Bouvigne, 2000-2005 Alexander
//! Leidinger. FLAME modifications 2026-12-11/13/16 (NEON paths,
//! skipped here; masking changes ported). LGPL-2.0-or-later, same
//! as LAME/FLAME.

use crate::api::{LameGlobalFlags, MpegMode};
use crate::fft::{fft_long, fft_short, init_fft};
use crate::types::{
    rpelev, rpelev2, sample_t, temporalmask_sustain_sec, Ath, BLKSIZE_s, HBLKSIZE_s, IiiPsyRatio,
    IiiPsyXmin, LameInternalFlags, Max, Min, PsyConst, PsyConstCb2sb, PsyStateVar, SBMAX_l,
    SBMAX_s, SessionConfig, ShortBlock, BLKSIZE, CBANDS, DELBARK, FLOAT, FLOAT_MAX, HBLKSIZE,
    LOG10, NORM_TYPE, NSATTACKTHRE, NSATTACKTHRE_S, NS_MSFIX, NS_PREECHO_ATT0, NS_PREECHO_ATT1,
    NS_PREECHO_ATT2, PI, SAMPLES_PER_GRANULE, SHORT_TYPE, SQRT2, VO_SCALE,
};
use crate::util::{freq2bark, ATHformula};

/// Port of `NSFIRLEN` (psymodel.c): length of the attack-detection
/// high-pass FIR.
const NSFIRLEN: i32 = 21;

/// Port of `LN_TO_LOG10` (psymodel.c): `M_LN10 / 10`, a double.
const LN_TO_LOG10: f64 = LOG10 / 10.0;

/// Port of `I1LIMIT` (psymodel.c): mask-add near/far index limit.
/// (Only used to derive the `ma_max_*` constants below, as in C
/// where they are preprocessor values.)
#[allow(dead_code)]
const I1LIMIT: i32 = 8;
/// Port of `I2LIMIT` (psymodel.c).
#[allow(dead_code)]
const I2LIMIT: i32 = 23;
/// Port of `MLIMIT` (psymodel.c).
#[allow(dead_code)]
const MLIMIT: i32 = 15;

/// Port of `ma_max_i1` (psymodel.c): `pow(10, (I1LIMIT + 1) / 16.0)`
/// rounded to [`FLOAT`], as in C.
#[allow(clippy::excessive_precision, non_upper_case_globals)]
const ma_max_i1: FLOAT = 3.6517412725483771;
/// Port of `ma_max_i2` (psymodel.c): `pow(10, (I2LIMIT + 1) / 16.0)`.
#[allow(clippy::excessive_precision, non_upper_case_globals)]
const ma_max_i2: FLOAT = 31.622776601683793;
/// Port of `ma_max_m` (psymodel.c): `pow(10, MLIMIT / 10.0)`.
/// (Unused in this build, as in C without the analyzer hooks.)
#[allow(clippy::excessive_precision, non_upper_case_globals, dead_code)]
const ma_max_m: FLOAT = 31.622776601683793;

/// Port of `tab` (psymodel.c): masking table by tonality index,
/// from 0 dB (tone masks noise) to 9.3 dB (noise masks tone);
/// 8 dB are added after additive masking, giving 8 to 17.3 dB.
#[allow(non_upper_case_globals)]
const tab: [FLOAT; 9] = [
    1.0,     /* pow(10, -0) */
    0.79433, /* pow(10, -0.1) */
    0.63096, /* pow(10, -0.2) */
    0.63096, /* pow(10, -0.2) */
    0.63096, /* pow(10, -0.2) */
    0.63096, /* pow(10, -0.2) */
    0.63096, /* pow(10, -0.2) */
    0.25119, /* pow(10, -0.6) */
    0.11749, /* pow(10, -0.93) */
];

/// Port of `tab_mask_add_delta` (psymodel.c): near-mask window
/// half-width in partition bands, by tonality index.
#[allow(non_upper_case_globals)]
const tab_mask_add_delta: [i32; 9] = [2, 2, 2, 1, 1, 1, 0, 0, -1];

/// Port of `psycho_loudness_approx()` (psymodel.c): approximate
/// loudness squared as an equal-loudness-weighted power sum over
/// the first `BLKSIZE / 2` FFT energies, scaled so a signal near
/// clipping gives about 1.0. Scalar form; the NEON form is
/// skipped (see module docs). `VO_SCALE` is a double macro, so
/// the final scaling is done in `f64` and rounded to [`FLOAT`],
/// exactly as C.
fn psycho_loudness_approx(energy: &[FLOAT], eql_w: &[FLOAT]) -> FLOAT {
    let mut loudness_power: FLOAT = 0.0;
    /* apply weights to power in freq. bands */
    for i in 0..BLKSIZE / 2 {
        loudness_power += energy[i] * eql_w[i];
    }
    loudness_power = (loudness_power as f64 * VO_SCALE) as FLOAT;
    loudness_power
}

/// Port of `mask_add_delta()` (psymodel.c): distance in partition
/// bands within which `vbrpsy_mask_add_*` combines two maskers
/// non-linearly, selected by tonality index.
fn mask_add_delta(i: i32) -> i32 {
    debug_assert!(i < tab.len() as i32);
    tab_mask_add_delta[i as usize]
}

/// Port of `init_mask_add_max_values()` (psymodel.c): check that
/// the precomputed mask-add limits still equal the expressions
/// they come from. Compiles to nothing without debug assertions,
/// as in C under `NDEBUG`.
fn init_mask_add_max_values() {
    #[cfg(debug_assertions)]
    {
        let _ma_max_i1: FLOAT = 10f64.powf((I1LIMIT + 1) as f64 / 16.0) as FLOAT;
        let _ma_max_i2: FLOAT = 10f64.powf((I2LIMIT + 1) as f64 / 16.0) as FLOAT;
        let _ma_max_m: FLOAT = 10f64.powf(MLIMIT as f64 / 10.0) as FLOAT;
        debug_assert!((ma_max_i1 - _ma_max_i1).abs() as f64 <= f32::EPSILON as f64);
        debug_assert!((ma_max_i2 - _ma_max_i2).abs() as f64 <= f32::EPSILON as f64);
        debug_assert!((ma_max_m - _ma_max_m).abs() as f64 <= f32::EPSILON as f64);
    }
}

/// Port of `psy_fast_log10f()` (psymodel.c): fast approximate
/// `log10` for positive [`FLOAT`], by exponent extraction and a
/// polynomial in the mantissa. All arithmetic is `f32`, in the C
/// evaluation order; the bit tricks use `to_bits`/`from_bits`
/// where C `memcpy`s. Coefficients copied digit for digit
/// from C, hence the precision allowances.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn psy_fast_log10f(x: FLOAT) -> FLOAT {
    let u: u32 = x.to_bits();
    let u2: u32 = u.wrapping_add(0x004a_fb0d);
    let e: i32 = (u2 >> 23) as i32 - 127;
    let m_bits: u32 = (u2 & 0x007f_ffff).wrapping_add(0x3f35_04f3);
    let m: f32 = f32::from_bits(m_bits);
    let f: f32 = m - 1.0;
    let f2: f32 = f * f;
    let p0: f32 = 1.44270180 + f * -0.72120847;
    let p1: f32 = 0.47979388 + f * -0.36641326;
    let p2: f32 = 0.31840712 + f * -0.20685812;
    0.3010299956639812 * (e as f32 + f * (p0 + f2 * (p1 + f2 * p2)))
}

/// Port of `vbrpsy_mask_add_far()` (psymodel.c): combine two
/// masking contributions from far-apart bands — plain sum, or
/// only the larger one when it dominates by more than
/// `ma_max_i2`.
fn vbrpsy_mask_add_far(m1: FLOAT, m2: FLOAT) -> FLOAT {
    let hi: FLOAT = if m1 > m2 { m1 } else { m2 };
    let lo: FLOAT = if m1 > m2 { m2 } else { m1 };
    if hi < lo * ma_max_i2 {
        m1 + m2
    } else {
        hi
    }
}

/// Port of `vbrpsy_mask_add_near()` (psymodel.c): combine two
/// masking contributions from near bands — the sum boosted by a
/// factor that depends on their level ratio (FLAME's branchless
/// threshold lookup, scalar form; the NEON form is skipped).
/// Threshold constants copied digit for digit from C.
#[allow(clippy::excessive_precision)]
fn vbrpsy_mask_add_near(m1: FLOAT, m2: FLOAT) -> FLOAT {
    #[allow(non_upper_case_globals)]
    const table2: [FLOAT; 10] = [
        1.33352 * 1.33352,
        1.35879 * 1.35879,
        1.38454 * 1.38454,
        1.39497 * 1.39497,
        1.40548 * 1.40548,
        1.3537 * 1.3537,
        1.30382 * 1.30382,
        1.22321 * 1.22321,
        1.14758 * 1.14758,
        1.0,
    ];
    let hi: FLOAT = if m1 > m2 { m1 } else { m2 };
    let lo: FLOAT = if m1 > m2 { m2 } else { m1 };
    let i: usize;
    if lo <= 0.0 {
        return hi;
    }
    if hi >= lo * ma_max_i1 {
        return m1 + m2;
    }
    if hi >= lo * 1.77827941 {
        if hi >= lo * 2.37137371 {
            i = if hi >= lo * 3.16227766 {
                8
            } else if hi >= lo * 2.73841963 {
                7
            } else {
                6
            };
        } else {
            i = if hi >= lo * 2.05352503 { 5 } else { 4 };
        }
    } else if hi >= lo * 1.33352143 {
        i = if hi >= lo * 1.53992653 { 3 } else { 2 };
    } else {
        i = if hi >= lo * 1.15478198 { 1 } else { 0 };
    }
    (m1 + m2) * table2[i]
}

/// Port of `convert_partition2scalefac()` (psymodel.c): map
/// partition-band energies and thresholds onto scalefactor bands,
/// splitting a partition that crosses a scalefactor band boundary
/// between the two neighbors by `bo_weight`.
fn convert_partition2scalefac(
    gd: &PsyConstCb2sb,
    eb: &[FLOAT],
    thr: &[FLOAT],
    enn_out: &mut [FLOAT],
    thm_out: &mut [FLOAT],
) {
    let n: i32 = gd.n_sb;
    let mut enn: FLOAT = 0.0;
    let mut thmm: FLOAT = 0.0;
    let mut sb: i32 = 0;
    let mut b: i32 = 0;
    // C: for (sb = b = 0; sb < n; ++b, ++sb) { ... }
    while sb < n {
        let bo_sb: i32 = gd.bo[sb as usize];
        let npart: i32 = gd.npart;
        let b_lim: i32 = if bo_sb < npart { bo_sb } else { npart };
        while b < b_lim {
            debug_assert!(eb[b as usize] >= 0.0);
            debug_assert!(thr[b as usize] >= 0.0);
            enn += eb[b as usize];
            thmm += thr[b as usize];
            b += 1;
        }
        if b >= npart {
            enn_out[sb as usize] = enn;
            thm_out[sb as usize] = thmm;
            sb += 1;
            break;
        }
        debug_assert!(eb[b as usize] >= 0.0);
        debug_assert!(thr[b as usize] >= 0.0);
        {
            /* at transition sfb -> sfb+1 */
            let w_curr: FLOAT = gd.bo_weight[sb as usize];
            let w_next: FLOAT = 1.0 - w_curr;
            enn += w_curr * eb[b as usize];
            thmm += w_curr * thr[b as usize];
            enn_out[sb as usize] = enn;
            thm_out[sb as usize] = thmm;
            enn = w_next * eb[b as usize];
            thmm = w_next * thr[b as usize];
        }
        b += 1;
        sb += 1;
    }
    /* zero initialize the rest */
    while sb < n {
        enn_out[sb as usize] = 0.0;
        thm_out[sb as usize] = 0.0;
        sb += 1;
    }
}

/// Port of `convert_partition2scalefac_s()` (psymodel.c):
/// [`convert_partition2scalefac`] for one short sub-block, storing
/// into the per-channel short-block state. The C original takes
/// `gfc` and reads `sv_psy`/`cd_psy->s` from it; the split
/// references here are those two fields.
fn convert_partition2scalefac_s(
    psv: &mut PsyStateVar,
    gds: &PsyConstCb2sb,
    eb: &[FLOAT],
    thr: &[FLOAT],
    chn: i32,
    sblock: i32,
) {
    let mut enn = [0.0 as FLOAT; SBMAX_s];
    let mut thm = [0.0 as FLOAT; SBMAX_s];
    convert_partition2scalefac(gds, eb, thr, &mut enn, &mut thm);
    for sb in 0..SBMAX_s {
        psv.en[chn as usize].s[sb][sblock as usize] = enn[sb];
        psv.thm[chn as usize].s[sb][sblock as usize] = thm[sb];
    }
}

/// Port of `convert_partition2scalefac_l()` (psymodel.c):
/// [`convert_partition2scalefac`] for a long block, storing into
/// the per-channel long-block state. Split references as in
/// [`convert_partition2scalefac_s`].
fn convert_partition2scalefac_l(
    psv: &mut PsyStateVar,
    gdl: &PsyConstCb2sb,
    eb: &[FLOAT],
    thr: &[FLOAT],
    chn: i32,
) {
    // C writes directly into psv->en[chn].l / psv->thm[chn].l;
    // disjoint field borrows of the two arrays.
    let enn: &mut [FLOAT; SBMAX_l] = &mut psv.en[chn as usize].l;
    let thm: &mut [FLOAT; SBMAX_l] = &mut psv.thm[chn as usize].l;
    convert_partition2scalefac(gdl, eb, thr, enn, thm);
}

/// Port of `convert_partition2scalefac_l_to_s()` (psymodel.c):
/// derive short-block thresholds from a long-block analysis where
/// the short-block analysis did not run. The threshold is divided
/// by 64 and all three sub-blocks get the same value — a
/// placeholder, not an analysis. Split references as in
/// [`convert_partition2scalefac_s`].
fn convert_partition2scalefac_l_to_s(
    psv: &mut PsyStateVar,
    gds: &PsyConstCb2sb,
    eb: &[FLOAT],
    thr: &[FLOAT],
    chn: i32,
) {
    let mut enn = [0.0 as FLOAT; SBMAX_s];
    let mut thm = [0.0 as FLOAT; SBMAX_s];
    convert_partition2scalefac(gds, eb, thr, &mut enn, &mut thm);
    for sb in 0..SBMAX_s {
        // C: FLOAT const scale = 1. / 64.f; (double division,
        // rounded to FLOAT: exactly 1/64 either way).
        let scale: FLOAT = (1.0f64 / 64.0f32 as f64) as FLOAT;
        let tmp_enn: FLOAT = enn[sb];
        let tmp_thm: FLOAT = thm[sb] * scale;
        for sblock in 0..3 {
            psv.en[chn as usize].s[sb][sblock] = tmp_enn;
            psv.thm[chn as usize].s[sb][sblock] = tmp_thm;
        }
    }
}

/// Port of `NS_INTERP()` (psymodel.c): geometric interpolation,
/// `x` raised to `r` times `y` raised to `1 - r`. An `r` of 1 or
/// more returns `x`, one of 0 or less returns `y`.
#[allow(non_snake_case)]
fn NS_INTERP(x: FLOAT, y: FLOAT, r: FLOAT) -> FLOAT {
    /* was pow((x),(r))*pow((y),1-(r)) */
    if r >= 1.0 {
        return x;
    }
    if r <= 0.0 {
        return y;
    }
    if y > 0.0 {
        return (x / y).powf(r) * y;
    }
    0.0 /* never happens */
}

/// Port of `pecalc_s()` (psymodel.c): perceptual entropy of a
/// short-block granule — a per-band weight times the log ratio of
/// energy to threshold, summed over bands above threshold. The
/// band weights are tuned for 44.1 kHz only. `LOG10` is the
/// double `M_LN10`, so the capped term is computed in `f64` and
/// rounded on accumulation, exactly as C.
fn pecalc_s(mr: &IiiPsyRatio, masking_lower: FLOAT) -> FLOAT {
    #[allow(non_upper_case_globals)]
    const regcoef_s: [FLOAT; 12] = [
        11.8, /* these values are tuned only for 44.1kHz... */
        13.6, 17.2, 32.0, 46.5, 51.3, 57.5, 67.1, 71.5, 84.6, 97.6, 130.0,
        /* 255.8 */
    ];
    let mut pe_s: FLOAT = 1236.28 / 4.0;
    for sb in 0..SBMAX_s - 1 {
        for sblock in 0..3 {
            let thm: FLOAT = mr.thm.s[sb][sblock];
            debug_assert!(sb < regcoef_s.len());
            if thm > 0.0 {
                let x: FLOAT = thm * masking_lower;
                let en: FLOAT = mr.en.s[sb][sblock];
                if en > x {
                    if en > x * 1e10 {
                        pe_s = (pe_s as f64 + regcoef_s[sb] as f64 * (10.0f32 as f64 * LOG10))
                            as FLOAT;
                    } else {
                        debug_assert!(x > 0.0);
                        pe_s += regcoef_s[sb] * psy_fast_log10f(en / x);
                    }
                }
            }
        }
    }
    pe_s
}

/// Port of `pecalc_l()` (psymodel.c): perceptual entropy of a
/// long-block granule. See [`pecalc_s`].
fn pecalc_l(mr: &IiiPsyRatio, masking_lower: FLOAT) -> FLOAT {
    #[allow(non_upper_case_globals)]
    const regcoef_l: [FLOAT; 21] = [
        6.8, /* these values are tuned only for 44.1kHz... */
        5.8, 5.8, 6.4, 6.5, 9.9, 12.1, 14.4, 15.0, 18.9, 21.6, 26.9, 34.2, 40.2, 46.8, 56.5, 60.7,
        73.9, 85.7, 93.4, 126.1,
        /* 241.3 */
    ];
    let mut pe_l: FLOAT = 1124.23 / 4.0;
    for sb in 0..SBMAX_l - 1 {
        let thm: FLOAT = mr.thm.l[sb];
        debug_assert!(sb < regcoef_l.len());
        if thm > 0.0 {
            let x: FLOAT = thm * masking_lower;
            let en: FLOAT = mr.en.l[sb];
            if en > x {
                if en > x * 1e10 {
                    pe_l = (pe_l as f64 + regcoef_l[sb] as f64 * (10.0f32 as f64 * LOG10)) as FLOAT;
                } else {
                    debug_assert!(x > 0.0);
                    pe_l += regcoef_l[sb] * psy_fast_log10f(en / x);
                }
            }
        }
    }
    pe_l
}

/// Port of `calc_energy()` (psymodel.c): total, peak and mean FFT
/// line energy for each partition band. Scalar form; the NEON
/// form is skipped (see module docs).
fn calc_energy(
    l: &PsyConstCb2sb,
    fftenergy: &[FLOAT],
    eb: &mut [FLOAT],
    max: &mut [FLOAT],
    avg: &mut [FLOAT],
) {
    let mut j: i32 = 0;
    for b in 0..l.npart {
        let nl: i32 = l.numlines[b as usize];
        let mut ebb: FLOAT = 0.0;
        let mut m: FLOAT = 0.0;
        for _i in 0..nl {
            let el: FLOAT = fftenergy[j as usize];
            debug_assert!(el >= 0.0);
            ebb += el;
            if m < el {
                m = el;
            }
            j += 1;
        }
        eb[b as usize] = ebb;
        max[b as usize] = m;
        avg[b as usize] = ebb * l.rnumlines[b as usize];
        debug_assert!(l.rnumlines[b as usize] >= 0.0);
        debug_assert!(ebb >= 0.0);
        debug_assert!(eb[b as usize] >= 0.0);
        debug_assert!(max[b as usize] >= 0.0);
        debug_assert!(avg[b as usize] >= 0.0);
    }
}

/// Port of `calc_mask_index()` (psymodel.c): tonality index per
/// partition band, from the ratio of peak to mean line energy
/// over the band and its two neighbors. The index selects an
/// entry in [`tab`]. All arithmetic is [`FLOAT`]; the final
/// `(int)` truncation and `unsigned char` store wrap exactly as
/// C.
fn calc_mask_index(gd: &PsyConstCb2sb, max: &[FLOAT], avg: &[FLOAT], mask_idx: &mut [u8]) {
    let last_tab_entry: i32 = tab.len() as i32 - 1;
    let mut b: i32 = 0;
    let mut a: FLOAT = avg[b as usize] + avg[(b + 1) as usize];
    debug_assert!(a >= 0.0);
    if a > 0.0 {
        let mut m: FLOAT = max[b as usize];
        if m < max[(b + 1) as usize] {
            m = max[(b + 1) as usize];
        }
        debug_assert!(gd.numlines[b as usize] + gd.numlines[(b + 1) as usize] - 1 > 0);
        a = 20.0 * (m * 2.0 - a)
            / (a * (gd.numlines[b as usize] + gd.numlines[(b + 1) as usize] - 1) as FLOAT);
        let mut k: i32 = a as i32;
        if k > last_tab_entry {
            k = last_tab_entry;
        }
        mask_idx[b as usize] = k as u8;
    } else {
        mask_idx[b as usize] = 0;
    }

    for bb in 1..gd.npart - 1 {
        b = bb;
        a = avg[(b - 1) as usize] + avg[b as usize] + avg[(b + 1) as usize];
        debug_assert!(a >= 0.0);
        if a > 0.0 {
            let mut m: FLOAT = max[(b - 1) as usize];
            if m < max[b as usize] {
                m = max[b as usize];
            }
            if m < max[(b + 1) as usize] {
                m = max[(b + 1) as usize];
            }
            debug_assert!(
                gd.numlines[(b - 1) as usize]
                    + gd.numlines[b as usize]
                    + gd.numlines[(b + 1) as usize]
                    - 1
                    > 0
            );
            a = 20.0 * (m * 3.0 - a)
                / (a * (gd.numlines[(b - 1) as usize]
                    + gd.numlines[b as usize]
                    + gd.numlines[(b + 1) as usize]
                    - 1) as FLOAT);
            let mut k: i32 = a as i32;
            if k > last_tab_entry {
                k = last_tab_entry;
            }
            mask_idx[b as usize] = k as u8;
        } else {
            mask_idx[b as usize] = 0;
        }
    }
    // C leaves b at gd->npart - 1 after the loop (also when the
    // loop body never runs, npart == 2 leaves b == 0... in that
    // case the C asserts below would fire; real layouts have
    // npart >> 2). Reproduce the C value:
    b = gd.npart - 1;
    debug_assert!(b > 0);

    a = avg[(b - 1) as usize] + avg[b as usize];
    debug_assert!(a >= 0.0);
    if a > 0.0 {
        let mut m: FLOAT = max[(b - 1) as usize];
        if m < max[b as usize] {
            m = max[b as usize];
        }
        debug_assert!(gd.numlines[(b - 1) as usize] + gd.numlines[b as usize] - 1 > 0);
        a = 20.0 * (m * 2.0 - a)
            / (a * (gd.numlines[(b - 1) as usize] + gd.numlines[b as usize] - 1) as FLOAT);
        let mut k: i32 = a as i32;
        if k > last_tab_entry {
            k = last_tab_entry;
        }
        mask_idx[b as usize] = k as u8;
    } else {
        mask_idx[b as usize] = 0;
    }
    debug_assert!(b == gd.npart - 1);
}

/// Port of `ms_from_lr()` (psymodel.c): turn the FFT of the left
/// and right channel into the FFT of the mid and side channel, in
/// place, over the first `n` values. Scalar form; the NEON form
/// is skipped. `SQRT2` is a double macro, so `sqrt2_half` is the
/// double product rounded to [`FLOAT`], exactly as C.
fn ms_from_lr(l: &mut [FLOAT], r: &mut [FLOAT], n: i32) {
    let sqrt2_half: FLOAT = (SQRT2 * 0.5f32 as f64) as FLOAT;
    for j in 0..n as usize {
        let lj: FLOAT = l[j];
        let rj: FLOAT = r[j];
        l[j] = (lj + rj) * sqrt2_half;
        r[j] = (lj - rj) * sqrt2_half;
    }
}

/// Port of `power_spectrum()` (psymodel.c): energy of each line
/// of a real FFT in `fht` layout (real parts up to `n / 2`,
/// imaginary parts above), into `n / 2 + 1` energies. Scalar
/// form; the NEON form is skipped.
fn power_spectrum(w: &[FLOAT], e: &mut [FLOAT], n: i32) {
    let half: i32 = n / 2;
    e[0] = w[0] * w[0];
    for k in 1..half {
        let re: FLOAT = w[k as usize];
        let im: FLOAT = w[(n - k) as usize];
        e[k as usize] = (re * re + im * im) * 0.5;
    }
    e[half as usize] = w[half as usize] * w[half as usize];
}

/// Port of `vbrpsy_compute_fft_l()` (psymodel.c): windowed
/// long-block FFT and its per-line energy, plus the channel's
/// total energy. Channels 2/3 (mid/side) derive their FFT from
/// the left/right rows of `wsamp_l` in place: channel 2 runs
/// [`ms_from_lr`] over both rows, channel 3 then reads the side
/// row. The C original takes a pointer to one row
/// (`wsamp_L + ch01`); the whole array is passed here because
/// the mid/side derivation needs both rows. The plotting writes
/// are skipped (see module docs), so `gr_out` is unused.
fn vbrpsy_compute_fft_l(
    gfc: &mut LameInternalFlags,
    buffer: &[&[sample_t]; 2],
    chn: i32,
    _gr_out: i32,
    fftenergy: &mut [FLOAT; HBLKSIZE],
    wsamp_l: &mut [[FLOAT; BLKSIZE]; 2],
) {
    let ch01: usize = (chn & 0x01) as usize;
    if chn < 2 {
        fft_long(gfc, &mut wsamp_l[ch01], chn, buffer);
    } else if chn == 2 {
        /* FFT data for mid and side channel is derived from L & R */
        let (row0, row1) = wsamp_l.split_at_mut(1);
        ms_from_lr(&mut row0[0], &mut row1[0], BLKSIZE as i32);
    }
    power_spectrum(&wsamp_l[ch01], fftenergy, BLKSIZE as i32);
    /* total energy */
    {
        let mut totalenergy: FLOAT = 0.0;
        // Scalar form; the NEON partial sums are skipped.
        for &e in &fftenergy[11..HBLKSIZE] {
            totalenergy += e;
        }
        gfc.sv_psy.tot_ener[chn as usize] = totalenergy;
    }
    // plt->energy/energy_save writes skipped: PlottingData is
    // still opaque (see module docs).
}

/// Port of `vbrpsy_compute_fft_s()` (psymodel.c): windowed FFT
/// and per-line energy for one short sub-block. Mid/side
/// derivation as in [`vbrpsy_compute_fft_l`], per sub-block row.
fn vbrpsy_compute_fft_s(
    gfc: &LameInternalFlags,
    buffer: &[&[sample_t]; 2],
    chn: i32,
    sblock: i32,
    fftenergy_s: &mut [[FLOAT; HBLKSIZE_s]; 3],
    wsamp_s: &mut [[[FLOAT; BLKSIZE_s]; 3]; 2],
) {
    let ch01: usize = (chn & 0x01) as usize;
    if sblock == 0 && chn < 2 {
        fft_short(gfc, &mut wsamp_s[ch01], chn, buffer);
    }
    if chn == 2 {
        /* FFT data for mid and side channel is derived from L & R */
        let (row0, row1) = wsamp_s.split_at_mut(1);
        ms_from_lr(
            &mut row0[0][sblock as usize],
            &mut row1[0][sblock as usize],
            BLKSIZE_s as i32,
        );
    }
    power_spectrum(
        &wsamp_s[ch01][sblock as usize],
        &mut fftenergy_s[sblock as usize],
        BLKSIZE_s as i32,
    );
}

/// Port of `vbrpsy_compute_loudness_approximation_l()`
/// (psymodel.c): store the loudness of the granule for
/// `adjust_ATH`, delayed by one granule. No loudness for
/// mid/side channels. A missing `ATH` (NULL dereference in C) is
/// treated as all-zero equal-loudness weights.
fn vbrpsy_compute_loudness_approximation_l(
    gfc: &mut LameInternalFlags,
    gr_out: i32,
    chn: i32,
    fftenergy: &[FLOAT; HBLKSIZE],
) {
    if chn < 2 {
        /* no loudness for mid/side ch */
        let eql_w: [FLOAT; BLKSIZE / 2] = match gfc.ATH.as_deref() {
            Some(ath) => ath.eql_w,
            None => [0.0; BLKSIZE / 2],
        };
        gfc.ov_psy.loudness_sq[gr_out as usize][chn as usize] =
            gfc.sv_psy.loudness_sq_save[chn as usize];
        gfc.sv_psy.loudness_sq_save[chn as usize] = psycho_loudness_approx(fftenergy, &eql_w);
    }
}

/// Port of `vbrpsy_return_previous()` (psymodel.c): return the
/// maskings and energies of the previous granule to the caller
/// (the model's one-granule delay).
#[allow(clippy::too_many_arguments)]
fn vbrpsy_return_previous(
    psv: &PsyStateVar,
    gr_out: i32,
    n_chn_out: i32,
    n_chn_psy: i32,
    masking_ratio: &mut [[IiiPsyRatio; 2]; 2],
    masking_ms_ratio: &mut [[IiiPsyRatio; 2]; 2],
    energy: &mut [FLOAT; 4],
) {
    for chn in 0..n_chn_out {
        masking_ratio[gr_out as usize][chn as usize].en = psv.en[chn as usize];
        masking_ratio[gr_out as usize][chn as usize].thm = psv.thm[chn as usize];
        if n_chn_psy > 2 {
            /* MS maskings */
            masking_ms_ratio[gr_out as usize][chn as usize].en = psv.en[(chn + 2) as usize];
            masking_ms_ratio[gr_out as usize][chn as usize].thm = psv.thm[(chn + 2) as usize];
        }
    }
    for chn in 0..n_chn_psy {
        energy[chn as usize] = psv.tot_ener[chn as usize];
    }
}

/// Port of `vbrpsy_attack_detection()` (psymodel.c): detect
/// transients and choose long or short blocks. The granule is
/// high-pass filtered at fs/4, split into nine sub-blocks, and
/// each sub-block's peak is compared with the one two positions
/// earlier; a ratio above the configured threshold is an attack.
/// Periodic-signal and pulse refinements follow. This also
/// returns the previous granule's maskings via
/// [`vbrpsy_return_previous`]. Scalar form; the NEON forms are
/// skipped, as are the plotting writes (see module docs).
/// `buffer[chn]` must hold at least
/// `SAMPLES_PER_GRANULE - 350 - NSFIRLEN + 192 + SAMPLES_PER_GRANULE + 20`
/// samples from the FIR offset, as in C; shorter slices panic on
/// indexing where C would read out of bounds.
#[allow(clippy::too_many_arguments)]
fn vbrpsy_attack_detection(
    gfc: &mut LameInternalFlags,
    buffer: &[&[sample_t]; 2],
    gr_out: i32,
    masking_ratio: &mut [[IiiPsyRatio; 2]; 2],
    masking_ms_ratio: &mut [[IiiPsyRatio; 2]; 2],
    energy: &mut [FLOAT; 4],
    sub_short_factor: &mut [[FLOAT; 3]; 4],
    ns_attacks: &mut [[i32; 4]; 4],
    uselongblock: &mut [i32; 2],
) {
    let mut ns_hpfsmpl = [[0.0 as FLOAT; SAMPLES_PER_GRANULE]; 2];
    let cfg: SessionConfig = gfc.cfg;
    let n_chn_out: i32 = cfg.channels_out;
    /* chn=2 and 3 = Mid and Side channels */
    let n_chn_psy: i32 = if cfg.mode == MpegMode::JOINT_STEREO {
        4
    } else {
        n_chn_out
    };
    let attack_threshold: [FLOAT; 4] = match gfc.cd_psy.as_deref() {
        Some(cd_psy) => cd_psy.attack_threshold,
        None => [0.0; 4],
    };

    vbrpsy_return_previous(
        &gfc.sv_psy,
        gr_out,
        n_chn_out,
        n_chn_psy,
        masking_ratio,
        masking_ms_ratio,
        energy,
    );
    /* Don't copy the input buffer into a temporary buffer */
    for chn in 0..n_chn_out {
        /* apply high pass filter of fs/4: even taps are ~1e-17
        (zero), only 5 symmetric odd taps contribute */
        let firbuf: &[sample_t] =
            &buffer[chn as usize][SAMPLES_PER_GRANULE - 350 - NSFIRLEN as usize + 192..];
        let c1: FLOAT = -0.00851586 * 2.0;
        let c3: FLOAT = 0.0209036 * 2.0;
        let c5: FLOAT = -0.0438162 * 2.0;
        let c7: FLOAT = 0.0931738 * 2.0;
        let c9: FLOAT = -0.313819 * 2.0;
        for i in 0..SAMPLES_PER_GRANULE {
            ns_hpfsmpl[chn as usize][i] = firbuf[i + 10]
                + c1 * (firbuf[i + 1] + firbuf[i + 20])
                + c3 * (firbuf[i + 3] + firbuf[i + 18])
                + c5 * (firbuf[i + 5] + firbuf[i + 16])
                + c7 * (firbuf[i + 7] + firbuf[i + 14])
                + c9 * (firbuf[i + 9] + firbuf[i + 12]);
        }
    }
    for chn in 0..n_chn_psy {
        let mut attack_intensity = [0.0 as FLOAT; 12];
        let mut en_subshort = [0.0 as FLOAT; 12];
        let mut en_short = [0.0 as FLOAT; 4];
        let mut ns_uselongblock: i32 = 1;

        if chn == 2 {
            for i in 0..SAMPLES_PER_GRANULE {
                let l: FLOAT = ns_hpfsmpl[0][i];
                let r: FLOAT = ns_hpfsmpl[1][i];
                ns_hpfsmpl[0][i] = l + r;
                ns_hpfsmpl[1][i] = l - r;
            }
        }
        /* determine the block type (window type) */
        /* calculate energies of each sub-shortblocks */
        for i in 0..3usize {
            en_subshort[i] = gfc.sv_psy.last_en_subshort[chn as usize][i + 6];
            debug_assert!(gfc.sv_psy.last_en_subshort[chn as usize][i + 4] > 0.0);
            attack_intensity[i] = en_subshort[i] / gfc.sv_psy.last_en_subshort[chn as usize][i + 4];
            en_short[0] += en_subshort[i];
        }

        // C walks pf through ns_hpfsmpl[chn & 1] in steps of
        // SAMPLES_PER_GRANULE / 9; pf_off is that offset.
        let pf_ch: usize = (chn & 1) as usize;
        let mut pf_off: usize = 0;
        for i in 0..9usize {
            let pfe_off: usize = pf_off + SAMPLES_PER_GRANULE / 9;
            let mut p: FLOAT = 1.0;
            while pf_off < pfe_off {
                let ap: FLOAT = ns_hpfsmpl[pf_ch][pf_off].abs();
                if p < ap {
                    p = ap;
                }
                pf_off += 1;
            }
            gfc.sv_psy.last_en_subshort[chn as usize][i] = p;
            en_subshort[i + 3] = p;
            en_short[1 + i / 3] += p;
            if p > en_subshort[i + 3 - 2] {
                debug_assert!(en_subshort[i + 3 - 2] > 0.0);
                p /= en_subshort[i + 3 - 2];
            } else if en_subshort[i + 3 - 2] > p * 10.0 {
                debug_assert!(p > 0.0);
                p = en_subshort[i + 3 - 2] / (p * 10.0);
            } else {
                p = 0.0;
            }
            attack_intensity[i + 3] = p;
        }

        /* pulse like signal detection for fatboy.wav and so on */
        for i in 0..3usize {
            let enn: FLOAT =
                en_subshort[i * 3 + 3] + en_subshort[i * 3 + 4] + en_subshort[i * 3 + 5];
            let mut factor: FLOAT = 1.0;
            if en_subshort[i * 3 + 5] * 6.0 < enn {
                factor *= 0.5;
                if en_subshort[i * 3 + 4] * 6.0 < enn {
                    factor *= 0.5;
                }
            }
            sub_short_factor[chn as usize][i] = factor;
        }

        // plt->ers/ers_save writes skipped (see module docs).

        /* compare energies between sub-shortblocks */
        {
            let x: FLOAT = attack_threshold[chn as usize];
            for i in 0..12usize {
                if ns_attacks[chn as usize][i / 3] == 0 && attack_intensity[i] > x {
                    ns_attacks[chn as usize][i / 3] = (i % 3) as i32 + 1;
                }
            }
        }
        /* should have energy change between short blocks, in
        order to avoid periodic signals */
        for i in 1..4usize {
            let u: FLOAT = en_short[i - 1];
            let v: FLOAT = en_short[i];
            let m: FLOAT = Max(u, v);
            if m < 40000.0 {
                /* (2) */
                if u < 1.7 * v && v < 1.7 * u {
                    /* (1) */
                    if i == 1 && ns_attacks[chn as usize][0] <= ns_attacks[chn as usize][i] {
                        ns_attacks[chn as usize][0] = 0;
                    }
                    ns_attacks[chn as usize][i] = 0;
                }
            }
        }

        if ns_attacks[chn as usize][0] <= gfc.sv_psy.last_attacks[chn as usize] {
            ns_attacks[chn as usize][0] = 0;
        }

        if gfc.sv_psy.last_attacks[chn as usize] == 3
            || ns_attacks[chn as usize][0]
                + ns_attacks[chn as usize][1]
                + ns_attacks[chn as usize][2]
                + ns_attacks[chn as usize][3]
                != 0
        {
            ns_uselongblock = 0;

            if ns_attacks[chn as usize][1] != 0 && ns_attacks[chn as usize][0] != 0 {
                ns_attacks[chn as usize][1] = 0;
            }
            if ns_attacks[chn as usize][2] != 0 && ns_attacks[chn as usize][1] != 0 {
                ns_attacks[chn as usize][2] = 0;
            }
            if ns_attacks[chn as usize][3] != 0 && ns_attacks[chn as usize][2] != 0 {
                ns_attacks[chn as usize][3] = 0;
            }
        }

        if chn < 2 {
            uselongblock[chn as usize] = ns_uselongblock;
        } else if ns_uselongblock == 0 {
            uselongblock[0] = 0;
            uselongblock[1] = 0;
        }
    }
}

/// Port of `vbrpsy_skip_masking_s()` (psymodel.c): move the
/// short-block spreading state on by one granule when the
/// short-block masking of the granule was not computed.
fn vbrpsy_skip_masking_s(gfc: &mut LameInternalFlags, chn: i32, sblock: i32) {
    if sblock == 0 {
        let n: i32 = match gfc.cd_psy.as_deref() {
            Some(cd_psy) => cd_psy.s.npart,
            None => 0,
        };
        for b in 0..n as usize {
            gfc.sv_psy.nb_s2[chn as usize][b] = gfc.sv_psy.nb_s1[chn as usize][b];
        }
    }
}

/// Port of `bound_threshold()` (psymodel.c): apply the two limits
/// to the masking threshold of a partition — not above the
/// peak-line limit, and not above the band energy itself, with
/// the `masking_lower` factor applied around the energy limit.
fn bound_threshold(
    mut thr: FLOAT,
    max: FLOAT,
    minval: FLOAT,
    avg_mask: FLOAT,
    masking_lower: FLOAT,
    eb: FLOAT,
) -> FLOAT {
    let mut x: FLOAT = max;
    x *= minval;
    x *= avg_mask;
    if thr > x {
        thr = x;
    }
    if masking_lower > 1.0 {
        thr *= masking_lower;
    }
    if thr > eb {
        thr = eb;
    }
    if masking_lower < 1.0 {
        thr *= masking_lower;
    }
    thr
}

/// Port of `vbrpsy_compute_masking_s()` (psymodel.c): masking
/// thresholds for one short sub-block. Spreads each partition's
/// energy over its neighbors through the precomputed spreading
/// matrix, combines contributions with the mask-add functions,
/// scales by the tonality of the contributing bands, and bounds
/// the result. Pre-echo control for short blocks happens later,
/// in [`L3psycho_anal_vbr`]. Scalar form; the NEON 3-subblock
/// form is skipped (see module docs).
fn vbrpsy_compute_masking_s(
    gfc: &mut LameInternalFlags,
    fftenergy_s: &[[FLOAT; HBLKSIZE_s]; 3],
    eb: &mut [FLOAT; CBANDS],
    thr: &mut [FLOAT; CBANDS],
    chn: i32,
    sblock: i32,
) {
    let qnt_masking_lower: FLOAT = gfc.sv_qnt.masking_lower;
    let psv: &mut PsyStateVar = &mut gfc.sv_psy;
    let gds: &PsyConstCb2sb = match gfc.cd_psy.as_deref() {
        Some(cd_psy) => &cd_psy.s,
        None => return,
    };
    let mut max = [0.0 as FLOAT; CBANDS];
    let mut avg = [0.0 as FLOAT; CBANDS];
    let mut eb_tab = [0.0 as FLOAT; CBANDS];
    let mut mask_idx_s = [0u8; CBANDS];

    calc_energy(gds, &fftenergy_s[sblock as usize], eb, &mut max, &mut avg);
    calc_mask_index(gds, &max, &avg, &mut mask_idx_s);
    for b in 0..gds.npart as usize {
        eb_tab[b] = eb[b] * tab[mask_idx_s[b] as usize];
    }
    let mut j: i32 = 0;
    let mut b: i32 = 0;
    while b < gds.npart {
        let mut kk: i32 = gds.s3ind[b as usize][0];
        let last: i32 = gds.s3ind[b as usize][1];
        let delta: i32 = mask_add_delta(mask_idx_s[b as usize] as i32);
        let near_lo: i32 = b - delta;
        let near_hi: i32 = b + delta;
        let masking_lower: FLOAT = gds.masking_lower[b as usize] * qnt_masking_lower;

        let mut dd: i32 = mask_idx_s[kk as usize] as i32;
        let dd_n: i32 = last - kk + 1;
        let mut ecb: FLOAT = gds.s3[j as usize] * eb_tab[kk as usize];
        j += 1;
        kk += 1;
        {
            let lim1: i32 = if near_lo - 1 < last {
                near_lo - 1
            } else {
                last
            };
            while kk <= lim1 {
                dd += mask_idx_s[kk as usize] as i32;
                ecb = vbrpsy_mask_add_far(ecb, gds.s3[j as usize] * eb_tab[kk as usize]);
                j += 1;
                kk += 1;
            }
        }
        {
            let lim2: i32 = if near_hi < last { near_hi } else { last };
            while kk <= lim2 {
                dd += mask_idx_s[kk as usize] as i32;
                ecb = vbrpsy_mask_add_near(ecb, gds.s3[j as usize] * eb_tab[kk as usize]);
                j += 1;
                kk += 1;
            }
        }
        while kk <= last {
            dd += mask_idx_s[kk as usize] as i32;
            ecb = vbrpsy_mask_add_far(ecb, gds.s3[j as usize] * eb_tab[kk as usize]);
            j += 1;
            kk += 1;
        }
        dd = (1 + 2 * dd) / (2 * dd_n);
        let avg_mask: FLOAT = tab[dd as usize] * 0.5;
        ecb *= avg_mask;
        thr[b as usize] = ecb;
        psv.nb_s2[chn as usize][b as usize] = psv.nb_s1[chn as usize][b as usize];
        psv.nb_s1[chn as usize][b as usize] = ecb;
        thr[b as usize] = bound_threshold(
            thr[b as usize],
            max[b as usize],
            gds.minval[b as usize],
            avg_mask,
            masking_lower,
            eb[b as usize],
        );
        debug_assert!(thr[b as usize] >= 0.0);
        b += 1;
    }
    while b < CBANDS as i32 {
        eb[b as usize] = 0.0;
        thr[b as usize] = 0.0;
        b += 1;
    }
}

/// Port of `vbrpsy_compute_masking_l()` (psymodel.c): masking
/// thresholds for a long block, including pre-echo control over
/// time — the threshold may not rise much above the thresholds
/// of the two granules before (`rpelev`/`rpelev2`), so the noise
/// floor cannot rise before a loud passage arrives to mask it.
/// Spreading, mask-add and bounding as in
/// [`vbrpsy_compute_masking_s`]. Scalar form; the NEON 4-channel
/// form is skipped (see module docs). `NS_PREECHO_ATT2` is a
/// double macro, so that product is computed in `f64` and
/// rounded to [`FLOAT`], exactly as C.
fn vbrpsy_compute_masking_l(
    gfc: &mut LameInternalFlags,
    fftenergy: &[FLOAT; HBLKSIZE],
    eb_l: &mut [FLOAT; CBANDS],
    thr: &mut [FLOAT; CBANDS],
    chn: i32,
) {
    let qnt_masking_lower: FLOAT = gfc.sv_qnt.masking_lower;
    let psv: &mut PsyStateVar = &mut gfc.sv_psy;
    let gdl: &PsyConstCb2sb = match gfc.cd_psy.as_deref() {
        Some(cd_psy) => &cd_psy.l,
        None => return,
    };
    let mut max = [0.0 as FLOAT; CBANDS];
    let mut avg = [0.0 as FLOAT; CBANDS];
    let mut eb_tab = [0.0 as FLOAT; CBANDS];
    // C mask_idx_l is CBANDS + 2 wide.
    let mut mask_idx_l = [0u8; CBANDS + 2];

    /* Calculate the energy and the tonality of each partition. */
    calc_energy(gdl, fftenergy, eb_l, &mut max, &mut avg);
    calc_mask_index(gdl, &max, &avg, &mut mask_idx_l);
    for b in 0..gdl.npart as usize {
        eb_tab[b] = eb_l[b] * tab[mask_idx_l[b] as usize];
    }

    /* convolve the partitioned energy and unpredictability with
    the spreading function, s3_l[b][k] */
    let mut k: i32 = 0;
    let mut b: i32 = 0;
    while b < gdl.npart {
        let masking_lower: FLOAT = gdl.masking_lower[b as usize] * qnt_masking_lower;
        /* convolve the partitioned energy with the spreading function */
        let mut kk: i32 = gdl.s3ind[b as usize][0];
        let last: i32 = gdl.s3ind[b as usize][1];
        let delta: i32 = mask_add_delta(mask_idx_l[b as usize] as i32);
        let near_lo: i32 = b - delta;
        let near_hi: i32 = b + delta;
        let mut dd: i32 = mask_idx_l[kk as usize] as i32;
        let dd_n: i32 = last - kk + 1;

        let mut ecb: FLOAT = gdl.s3[k as usize] * eb_tab[kk as usize];
        k += 1;
        kk += 1;
        {
            let lim1: i32 = if near_lo - 1 < last {
                near_lo - 1
            } else {
                last
            };
            while kk <= lim1 {
                dd += mask_idx_l[kk as usize] as i32;
                ecb = vbrpsy_mask_add_far(ecb, gdl.s3[k as usize] * eb_tab[kk as usize]);
                k += 1;
                kk += 1;
            }
        }
        {
            let lim2: i32 = if near_hi < last { near_hi } else { last };
            while kk <= lim2 {
                dd += mask_idx_l[kk as usize] as i32;
                ecb = vbrpsy_mask_add_near(ecb, gdl.s3[k as usize] * eb_tab[kk as usize]);
                k += 1;
                kk += 1;
            }
        }
        while kk <= last {
            dd += mask_idx_l[kk as usize] as i32;
            ecb = vbrpsy_mask_add_far(ecb, gdl.s3[k as usize] * eb_tab[kk as usize]);
            k += 1;
            kk += 1;
        }
        dd = (1 + 2 * dd) / (2 * dd_n);
        let avg_mask: FLOAT = tab[dd as usize] * 0.5;
        ecb *= avg_mask;

        /* long block pre-echo control */
        if psv.blocktype_old[(chn & 0x01) as usize] == SHORT_TYPE {
            let ecb_limit: FLOAT = rpelev as FLOAT * psv.nb_l1[chn as usize][b as usize];
            if ecb_limit > 0.0 {
                thr[b as usize] = Min(ecb, ecb_limit);
            } else {
                /* No long-block analysis exists for the previous
                granule; guess from the current band energy. */
                thr[b as usize] = Min(ecb, (eb_l[b as usize] as f64 * NS_PREECHO_ATT2) as FLOAT);
            }
        } else {
            let mut ecb_limit_2: FLOAT = rpelev2 as FLOAT * psv.nb_l2[chn as usize][b as usize];
            let mut ecb_limit_1: FLOAT = rpelev as FLOAT * psv.nb_l1[chn as usize][b as usize];
            if ecb_limit_2 <= 0.0 {
                ecb_limit_2 = ecb;
            }
            if ecb_limit_1 <= 0.0 {
                ecb_limit_1 = ecb;
            }
            let ecb_limit: FLOAT = if psv.blocktype_old[(chn & 0x01) as usize] == NORM_TYPE {
                Min(ecb_limit_1, ecb_limit_2)
            } else {
                ecb_limit_1
            };
            thr[b as usize] = Min(ecb, ecb_limit);
        }
        psv.nb_l2[chn as usize][b as usize] = psv.nb_l1[chn as usize][b as usize];
        psv.nb_l1[chn as usize][b as usize] = ecb;
        thr[b as usize] = bound_threshold(
            thr[b as usize],
            max[b as usize],
            gdl.minval[b as usize],
            avg_mask,
            masking_lower,
            eb_l[b as usize],
        );
        debug_assert!(thr[b as usize] >= 0.0);
        b += 1;
    }
    while b < CBANDS as i32 {
        eb_l[b as usize] = 0.0;
        thr[b as usize] = 0.0;
        b += 1;
    }
}

/// Port of `vbrpsy_compute_block_type()` (psymodel.c): apply the
/// configured short-block setting (coupled / dispensed / forced)
/// to the attack-detection decision of each channel.
fn vbrpsy_compute_block_type(cfg: &SessionConfig, uselongblock: &mut [i32; 2]) {
    if cfg.short_blocks == ShortBlock::short_block_coupled
        /* force both channels to use the same block type */
        && !(uselongblock[0] != 0 && uselongblock[1] != 0)
    {
        uselongblock[0] = 0;
        uselongblock[1] = 0;
    }

    for chn in 0..cfg.channels_out {
        /* disable short blocks */
        if cfg.short_blocks == ShortBlock::short_block_dispensed {
            uselongblock[chn as usize] = 1;
        }
        if cfg.short_blocks == ShortBlock::short_block_forced {
            uselongblock[chn as usize] = 0;
        }
    }
}

/// Port of `vbrpsy_apply_block_type()` (psymodel.c): decide the
/// block type of the previous granule (start/stop transitions
/// around short blocks) and return it in `blocktype_d`.
fn vbrpsy_apply_block_type(
    psv: &mut PsyStateVar,
    nch: i32,
    uselongblock: &[i32; 2],
    blocktype_d: &mut [i32; 2],
) {
    /* update the blocktype of the previous granule, since it
    depends on what happened in this granule */
    for chn in 0..nch as usize {
        let mut blocktype: i32 = NORM_TYPE;
        if uselongblock[chn] != 0 {
            /* no attack : use long blocks */
            debug_assert!(psv.blocktype_old[chn] != crate::types::START_TYPE);
            if psv.blocktype_old[chn] == SHORT_TYPE {
                blocktype = crate::types::STOP_TYPE;
            }
        } else {
            /* attack : use short blocks */
            blocktype = SHORT_TYPE;
            if psv.blocktype_old[chn] == NORM_TYPE {
                psv.blocktype_old[chn] = crate::types::START_TYPE;
            }
            if psv.blocktype_old[chn] == crate::types::STOP_TYPE {
                psv.blocktype_old[chn] = SHORT_TYPE;
            }
        }

        blocktype_d[chn] = psv.blocktype_old[chn]; /* value returned to calling program */
        psv.blocktype_old[chn] = blocktype; /* save for next call */
    }
}

/// Port of `vbrpsy_compute_MS_thresholds()` (psymodel.c): adjust
/// mid/side thresholds for joint-stereo coding (binaural masking
/// level difference, after Johnston & Ferreira 1992; the msfix
/// refinement is Naoki Shibata, 2000). FLAME additions: the
/// `mld_scale` multiplier on `cb_mld` (capped at 1.0, only when
/// positive) and the `msfix_hi_hz` relaxation — above that
/// frequency the msfix bound grows quadratically in octaves.
/// All arithmetic is [`FLOAT`], in the C evaluation order.
#[allow(clippy::too_many_arguments, non_snake_case)]
fn vbrpsy_compute_MS_thresholds(
    eb: &[[FLOAT; CBANDS]; 4],
    thr: &mut [[FLOAT; CBANDS]; 4],
    cb_mld: &[FLOAT; CBANDS],
    ath_cb: &[FLOAT; CBANDS],
    athlower: FLOAT,
    msfix: FLOAT,
    n: i32,
    numlines: &[i32; CBANDS],
    hz_per_line: FLOAT,
    msfix_hi_hz: FLOAT,
    mld_scale: FLOAT,
) {
    let msfix2_base: FLOAT = msfix * 2.0;
    let mut line_acc: i32 = 0;
    for b in 0..n as usize {
        let fc_b: FLOAT = (line_acc as FLOAT + 0.5 * numlines[b] as FLOAT) * hz_per_line;
        let mut msfix2: FLOAT = msfix2_base;
        line_acc += numlines[b];
        if msfix > 0.0 && msfix_hi_hz > 0.0 && fc_b > msfix_hi_hz {
            let oct: FLOAT = (fc_b / msfix_hi_hz).log2();
            msfix2 = msfix2_base * (1.0 + 4.0 * oct * oct);
        }
        let eb_m: FLOAT = eb[2][b];
        let eb_s: FLOAT = eb[3][b];
        let thm_l: FLOAT = thr[0][b];
        let thm_r: FLOAT = thr[1][b];
        let mut thm_m: FLOAT = thr[2][b];
        let mut thm_s: FLOAT = thr[3][b];
        let mut rside: FLOAT;
        let mut rmid: FLOAT;

        /* use this fix if L & R masking differs by 2db or less */
        if thm_l <= 1.58 * thm_r && thm_r <= 1.58 * thm_l {
            let ms_c: FLOAT = if mld_scale > 0.0 {
                Min(cb_mld[b] * mld_scale, 1.0)
            } else {
                cb_mld[b]
            };
            let mld_m: FLOAT = ms_c * eb_s;
            let mld_s: FLOAT = ms_c * eb_m;
            let tmp_m: FLOAT = Min(thm_s, mld_m);
            let tmp_s: FLOAT = Min(thm_m, mld_s);
            rmid = Max(thm_m, tmp_m);
            rside = Max(thm_s, tmp_s);
        } else {
            rmid = thm_m;
            rside = thm_s;
        }
        if msfix > 0.0 {
            /* Adjust M/S maskings if user set "msfix" */
            let ath: FLOAT = ath_cb[b] * athlower;
            let tmp_l: FLOAT = Max(thm_l, ath);
            let tmp_r: FLOAT = Max(thm_r, ath);
            let thm_lr: FLOAT = Min(tmp_l, tmp_r);
            thm_m = Max(rmid, ath);
            thm_s = Max(rside, ath);
            let thm_ms: FLOAT = thm_m + thm_s;
            if thm_ms > 0.0 && thm_lr * msfix2 < thm_ms {
                let f: FLOAT = thm_lr * msfix2 / thm_ms;
                thm_m *= f;
                thm_s *= f;
                debug_assert!(thm_ms > 0.0);
            }
            rmid = Min(thm_m, rmid);
            rside = Min(thm_s, rside);
        }
        if rmid > eb_m {
            rmid = eb_m;
        }
        if rside > eb_s {
            rside = eb_s;
        }
        thr[2][b] = rmid;
        thr[3][b] = rside;
    }
}

/// Port of `vbrpsy_short_preecho()` (psymodel.c): short-block
/// pre-echo control. Where an attack is near, each new short
/// block threshold is lowered towards the one before it, and the
/// pulse factor of the attack detection is applied. The
/// `NS_PREECHO_ATT*` macros are doubles, so those products are
/// computed in `f64` and rounded to [`FLOAT`] (for the
/// [`NS_INTERP`] argument, on conversion to its `FLOAT`
/// parameter), exactly as C.
fn vbrpsy_short_preecho(
    psv: &mut PsyStateVar,
    last_thm: &[IiiPsyXmin; 4],
    ns_attacks: &[[i32; 4]; 4],
    sub_short_factor: &[[FLOAT; 3]; 4],
    n_chn_psy: i32,
) {
    let pcfact: FLOAT = 0.6;
    for chn in 0..n_chn_psy as usize {
        for sb in 0..SBMAX_s {
            let mut new_thmm = [0.0 as FLOAT; 3];
            for sblock in 0..3usize {
                let mut thmm: FLOAT = psv.thm[chn].s[sb][sblock];
                thmm = (thmm as f64 * NS_PREECHO_ATT0) as FLOAT;

                let mut t1: FLOAT = thmm;
                let mut t2: FLOAT = thmm;
                let mut prev_thm: FLOAT = if sblock > 0 {
                    new_thmm[sblock - 1]
                } else {
                    last_thm[chn].s[sb][2]
                };
                if ns_attacks[chn][sblock] >= 2 || ns_attacks[chn][sblock + 1] == 1 {
                    t1 = NS_INTERP(prev_thm, thmm, (NS_PREECHO_ATT1 * pcfact as f64) as FLOAT);
                }
                thmm = Min(t1, thmm);
                if ns_attacks[chn][sblock] == 1 {
                    t2 = NS_INTERP(prev_thm, thmm, (NS_PREECHO_ATT2 * pcfact as f64) as FLOAT);
                } else if (sblock == 0 && psv.last_attacks[chn] == 3)
                    || (sblock > 0 && ns_attacks[chn][sblock - 1] == 3)
                {
                    /* 2nd preceding block */
                    match sblock {
                        0 => prev_thm = last_thm[chn].s[sb][1],
                        1 => prev_thm = last_thm[chn].s[sb][2],
                        _ => prev_thm = new_thmm[0],
                    }
                    t2 = NS_INTERP(prev_thm, thmm, (NS_PREECHO_ATT2 * pcfact as f64) as FLOAT);
                }

                thmm = Min(t2, thmm);

                /* pulse like signal detection for fatboy.wav and so on */
                thmm *= sub_short_factor[chn][sblock];

                new_thmm[sblock] = thmm;
            }
            psv.thm[chn].s[sb].copy_from_slice(&new_thmm);
        }
    }
}

/// Port of `L3psycho_anal_vbr()` (psymodel.c, declared in
/// psymodel.h): run the psychoacoustic model over one granule.
/// The single entry point, used by every encoding mode; the
/// results describe the **previous** granule, not the one in
/// `buffer`, because a block type is known only after the next
/// granule.
///
/// `buffer[chn]` is centered on the granule and must hold at
/// least `BLKSIZE` samples (the long FFT reads that many; attack
/// detection reads up to its FIR offset plus
/// `SAMPLES_PER_GRANULE + 20`). Shorter slices panic on indexing
/// where C would read out of bounds. Requires [`psymodel_init`]
/// to have run: without `cd_psy` (NULL dereference in C) this
/// returns early and leaves the outputs untouched. The plotting
/// writes are skipped (see module docs); only the presence of
/// the plotting data is preserved, as it gates the FLAME
/// perceptual-entropy shortcut. Scalar masking paths only; the
/// NEON 4-channel/3-subblock forms are skipped.
#[allow(clippy::too_many_arguments, non_snake_case)]
pub fn L3psycho_anal_vbr(
    gfc: &mut LameInternalFlags,
    buffer: &[&[sample_t]; 2],
    gr_out: i32,
    masking_ratio: &mut [[IiiPsyRatio; 2]; 2],
    masking_ms_ratio: &mut [[IiiPsyRatio; 2]; 2],
    percep_entropy: &mut [FLOAT; 2],
    percep_ms_entropy: &mut [FLOAT; 2],
    energy: &mut [FLOAT; 4],
    blocktype_d: &mut [i32; 2],
) {
    let cfg: SessionConfig = gfc.cfg;
    // C: plotting_data *plt = cfg->analysis ? gfc->pinfo : 0;
    // Only its presence is observable here (see module docs).
    let plt: bool = cfg.analysis != 0 && gfc.pinfo.is_some();
    if gfc.cd_psy.is_none() {
        return;
    }

    let last_thm: [IiiPsyXmin; 4] = gfc.sv_psy.thm;

    /* fft and energy calculation */
    let mut fftenergy = [0.0 as FLOAT; HBLKSIZE];
    let mut fftenergy_s = [[0.0 as FLOAT; HBLKSIZE_s]; 3];
    let mut wsamp_l = [[0.0 as FLOAT; BLKSIZE]; 2];
    let mut wsamp_s = [[[0.0 as FLOAT; BLKSIZE_s]; 3]; 2];
    let mut eb = [[0.0 as FLOAT; CBANDS]; 4];
    let mut thr = [[0.0 as FLOAT; CBANDS]; 4];

    let mut sub_short_factor = [[0.0 as FLOAT; 3]; 4];
    let ath_factor: FLOAT = if cfg.msfix > 0.0 {
        let adjust_factor: FLOAT = match gfc.ATH.as_deref() {
            Some(ath) => ath.adjust_factor,
            None => 0.0,
        };
        cfg.ATH_offset_factor * adjust_factor
    } else {
        1.0
    };

    /* block type */
    let mut ns_attacks = [[0i32; 4]; 4];
    let mut uselongblock = [1i32; 2];

    /* chn=2 and 3 = Mid and Side channels */
    let n_chn_psy: i32 = if cfg.mode == MpegMode::JOINT_STEREO {
        4
    } else {
        cfg.channels_out
    };

    vbrpsy_attack_detection(
        gfc,
        buffer,
        gr_out,
        masking_ratio,
        masking_ms_ratio,
        energy,
        &mut sub_short_factor,
        &mut ns_attacks,
        &mut uselongblock,
    );

    vbrpsy_compute_block_type(&cfg, &mut uselongblock);

    /* LONG BLOCK CASE */
    {
        // Scalar per-channel loop; the NEON 4-channel form
        // (vbrpsy_compute_masking_l_4ch) is skipped.
        for chn in 0..n_chn_psy {
            vbrpsy_compute_fft_l(gfc, buffer, chn, gr_out, &mut fftenergy, &mut wsamp_l);
            vbrpsy_compute_loudness_approximation_l(gfc, gr_out, chn, &fftenergy);
            vbrpsy_compute_masking_l(
                gfc,
                &fftenergy,
                &mut eb[chn as usize],
                &mut thr[chn as usize],
                chn,
            );
        }
        if cfg.mode == MpegMode::JOINT_STEREO && uselongblock[0] + uselongblock[1] == 2 {
            // Copy the tables out so the borrow of cd_psy/ATH does
            // not overlap the &mut thr.
            let (mld_cb, numlines, npart) = match gfc.cd_psy.as_deref() {
                Some(cd_psy) => (cd_psy.l.mld_cb, cd_psy.l.numlines, cd_psy.l.npart),
                None => ([0.0; CBANDS], [0; CBANDS], 0),
            };
            let ath_cb_l: [FLOAT; CBANDS] = match gfc.ATH.as_deref() {
                Some(ath) => ath.cb_l,
                None => [0.0; CBANDS],
            };
            vbrpsy_compute_MS_thresholds(
                &eb,
                &mut thr,
                &mld_cb,
                &ath_cb_l,
                ath_factor,
                cfg.msfix,
                npart,
                &numlines,
                cfg.samplerate_out as FLOAT / BLKSIZE as FLOAT,
                cfg.flame.msfix_hi_hz,
                cfg.flame.mld_scale,
            );
        }
        /* TODO: apply adaptive ATH masking here ?? */
        for chn in 0..n_chn_psy {
            let psv: &mut PsyStateVar = &mut gfc.sv_psy;
            if let Some(cd_psy) = gfc.cd_psy.as_deref() {
                convert_partition2scalefac_l(
                    psv,
                    &cd_psy.l,
                    &eb[chn as usize],
                    &thr[chn as usize],
                    chn,
                );
                convert_partition2scalefac_l_to_s(
                    psv,
                    &cd_psy.l_to_s,
                    &eb[chn as usize],
                    &thr[chn as usize],
                    chn,
                );
            }
        }
    }
    /* SHORT BLOCKS CASE */
    {
        let force_short_block_calc: i32 = match gfc.cd_psy.as_deref() {
            Some(cd_psy) => cd_psy.force_short_block_calc,
            None => 0,
        };
        // Scalar sblock-major loop; the NEON 3-subblock form
        // (vbrpsy_compute_masking_s_3sb) is skipped.
        for sblock in 0..3i32 {
            for chn in 0..n_chn_psy {
                let ch01: usize = (chn & 0x01) as usize;
                if uselongblock[ch01] != 0 && force_short_block_calc == 0 {
                    vbrpsy_skip_masking_s(gfc, chn, sblock);
                } else {
                    /* compute masking thresholds for short blocks */
                    vbrpsy_compute_fft_s(gfc, buffer, chn, sblock, &mut fftenergy_s, &mut wsamp_s);
                    vbrpsy_compute_masking_s(
                        gfc,
                        &fftenergy_s,
                        &mut eb[chn as usize],
                        &mut thr[chn as usize],
                        chn,
                        sblock,
                    );
                }
            }
            if cfg.mode == MpegMode::JOINT_STEREO && uselongblock[0] + uselongblock[1] == 0 {
                let (mld_cb, numlines, npart) = match gfc.cd_psy.as_deref() {
                    Some(cd_psy) => (cd_psy.s.mld_cb, cd_psy.s.numlines, cd_psy.s.npart),
                    None => ([0.0; CBANDS], [0; CBANDS], 0),
                };
                let ath_cb_s: [FLOAT; CBANDS] = match gfc.ATH.as_deref() {
                    Some(ath) => ath.cb_s,
                    None => [0.0; CBANDS],
                };
                vbrpsy_compute_MS_thresholds(
                    &eb,
                    &mut thr,
                    &mld_cb,
                    &ath_cb_s,
                    ath_factor,
                    cfg.msfix,
                    npart,
                    &numlines,
                    cfg.samplerate_out as FLOAT / BLKSIZE_s as FLOAT,
                    cfg.flame.msfix_hi_hz,
                    cfg.flame.mld_scale,
                );
            }
            /* TODO: apply adaptive ATH masking here ?? */
            for chn in 0..n_chn_psy {
                let ch01: usize = (chn & 0x01) as usize;
                if uselongblock[ch01] == 0 || force_short_block_calc != 0 {
                    let psv: &mut PsyStateVar = &mut gfc.sv_psy;
                    if let Some(cd_psy) = gfc.cd_psy.as_deref() {
                        convert_partition2scalefac_s(
                            psv,
                            &cd_psy.s,
                            &eb[chn as usize],
                            &thr[chn as usize],
                            chn,
                            sblock,
                        );
                    }
                }
            }
        }

        vbrpsy_short_preecho(
            &mut gfc.sv_psy,
            &last_thm,
            &ns_attacks,
            &sub_short_factor,
            n_chn_psy,
        );
    }
    for chn in 0..n_chn_psy as usize {
        gfc.sv_psy.last_attacks[chn] = ns_attacks[chn][2];
    }

    /* determine final block type */
    vbrpsy_apply_block_type(
        &mut gfc.sv_psy,
        cfg.channels_out,
        &uselongblock,
        blocktype_d,
    );

    /* compute the value of PE to return ... no delay and advance */
    if cfg.flame.enabled != 0 && !plt && (cfg.mode != MpegMode::JOINT_STEREO || cfg.force_ms != 0) {
        percep_entropy[0] = 0.0;
        percep_entropy[1] = 0.0;
    } else {
        for chn in 0..n_chn_psy {
            let (type_, mr): (i32, IiiPsyRatio) = if chn > 1 {
                let mut type_: i32 = NORM_TYPE;
                if blocktype_d[0] == SHORT_TYPE || blocktype_d[1] == SHORT_TYPE {
                    type_ = SHORT_TYPE;
                }
                (type_, masking_ms_ratio[gr_out as usize][(chn - 2) as usize])
            } else {
                (
                    blocktype_d[chn as usize],
                    masking_ratio[gr_out as usize][chn as usize],
                )
            };
            let pe: FLOAT = if type_ == SHORT_TYPE {
                pecalc_s(&mr, gfc.sv_qnt.masking_lower)
            } else {
                pecalc_l(&mr, gfc.sv_qnt.masking_lower)
            };
            // C: ppe[chn] with ppe = percep_entropy, or
            // percep_MS_entropy - 2 for chn > 1.
            if chn > 1 {
                percep_ms_entropy[(chn - 2) as usize] = pe;
            } else {
                percep_entropy[chn as usize] = pe;
            }
            // plt->pe write skipped (see module docs).
        }
    }
}

/// Port of `s3_func()` (psymodel.c): the spreading function — how
/// much a masker raises the threshold at a given bark distance,
/// in units of energy, normalized so spreading a flat spectrum
/// does not change it. The unsuffixed C literals are doubles, so
/// the curve arithmetic is `f64` with rounding to [`FLOAT`] on
/// each assignment, exactly as C.
fn s3_func(bark: FLOAT) -> FLOAT {
    let mut tempx: FLOAT = bark;
    if tempx >= 0.0 {
        tempx *= 3.0;
    } else {
        tempx *= 1.5;
    }

    let x: FLOAT = if (0.5..=2.5).contains(&tempx) {
        let temp: FLOAT = tempx - 0.5;
        // C: x = 8.0 * (temp * temp - 2.0 * temp);
        (8.0 * ((temp * temp) as f64 - 2.0 * temp as f64)) as FLOAT
    } else {
        0.0
    };
    tempx = (tempx as f64 + 0.474) as FLOAT;
    // C: tempy = 15.811389 + 7.5 * tempx - 17.5 * sqrt(1.0 + tempx * tempx);
    let tempy: FLOAT =
        (15.811389 + 7.5 * tempx as f64 - 17.5 * (1.0 + (tempx * tempx) as f64).sqrt()) as FLOAT;

    if tempy <= -60.0 {
        return 0.0;
    }

    // C: tempx = exp((x + tempy) * LN_TO_LOG10); x + tempy is
    // FLOAT arithmetic, the product and exp are double.
    tempx = ((x + tempy) as f64 * LN_TO_LOG10).exp() as FLOAT;

    /* Normalization: the integral of s3 over bark is 1. */
    // C: tempx /= .6609193; (double division)
    tempx = (tempx as f64 / 0.6609193) as FLOAT;
    tempx
}

/// Port of `stereo_demask()` (psymodel.c): weight that
/// `vbrpsy_compute_MS_thresholds` uses to move masking between
/// the mid and side channels; rises with frequency to a constant
/// level. `freq2bark` takes a [`FLOAT`], so `f` is rounded to
/// `f32` on the call, exactly as C.
fn stereo_demask(f: f64) -> FLOAT {
    /* setup stereo demasking thresholds */
    /* formula reverse engineered from plot in paper */
    let mut arg: f64 = freq2bark(f as FLOAT) as f64;
    arg = Min(arg, 15.5) / 15.5;

    10f64.powf(1.25 * (1.0 - (PI * arg).cos()) - 2.5) as FLOAT
}

/// Port of `init_numline()` (psymodel.c): lay out the partition
/// bands for one sample rate and transform size — assign each FFT
/// line to a partition of about `DELBARK` bark width, and for
/// each scalefactor band record in which partition the band ends
/// (`bo`), its center partition (`bm`), the split weight
/// (`bo_weight`) and the stereo demasking weight (`mld`).
/// `scalepos` is the scalefactor band boundary table
/// (`scalefac_band.l`/`.s`, `sbmax + 1` entries).
#[allow(clippy::manual_clamp)] // C if/else keeps NaN, clamp would not
fn init_numline(
    gd: &mut PsyConstCb2sb,
    mut sfreq: FLOAT,
    fft_size: i32,
    mdct_size: i32,
    sbmax: i32,
    scalepos: &[i32],
) {
    let mut b_frq = [0.0 as FLOAT; CBANDS + 1];
    let mdct_freq_frac: FLOAT = sfreq / (2.0 * mdct_size as FLOAT);
    let deltafreq: FLOAT = fft_size as FLOAT / (2.0 * mdct_size as FLOAT);
    let mut partition = [0i32; HBLKSIZE];
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ni: i32 = 0;
    sfreq /= fft_size as FLOAT;
    /* compute numlines, the number of spectral lines in each partition band */
    /* each partition band should be about DELBARK wide. */
    while i < CBANDS as i32 {
        let bark1: FLOAT = freq2bark(sfreq * j as FLOAT);
        b_frq[i as usize] = sfreq * j as FLOAT;

        let mut j2: i32 = j;
        // C: for (j2 = j; freq2bark(sfreq * j2) - bark1 < DELBARK
        //     && j2 <= fft_size / 2; j2++);
        // The subtraction is FLOAT, DELBARK is a double macro.
        while ((freq2bark(sfreq * j2 as FLOAT) - bark1) as f64) < DELBARK && j2 <= fft_size / 2 {
            j2 += 1;
        }
        let nl: i32 = j2 - j;
        gd.numlines[i as usize] = nl;
        gd.rnumlines[i as usize] = if nl > 0 { 1.0 / nl as FLOAT } else { 0.0 };

        ni = i + 1;

        while j < j2 {
            debug_assert!(j < HBLKSIZE as i32);
            partition[j as usize] = i;
            j += 1;
        }
        if j > fft_size / 2 {
            j = fft_size / 2;
            i += 1;
            break;
        }
        i += 1;
    }
    debug_assert!(i < CBANDS as i32);
    b_frq[i as usize] = sfreq * j as FLOAT;

    gd.n_sb = sbmax;
    gd.npart = ni;

    {
        let mut jj: i32 = 0;
        let mut ii: i32 = 0;
        while ii < gd.npart {
            let nl: i32 = gd.numlines[ii as usize];
            let freq: FLOAT = sfreq * (jj + nl / 2) as FLOAT;
            gd.mld_cb[ii as usize] = stereo_demask(freq as f64);
            jj += nl;
            ii += 1;
        }
        while ii < CBANDS as i32 {
            gd.mld_cb[ii as usize] = 1.0;
            ii += 1;
        }
    }
    for sfb in 0..sbmax {
        let start: i32 = scalepos[sfb as usize];
        let end: i32 = scalepos[(sfb + 1) as usize];

        // C: i1 = floor(.5 + deltafreq * (start - .5)); the
        // subtractions and sum are double, deltafreq is FLOAT.
        let mut i1: i32 = (0.5 + deltafreq as f64 * (start as f64 - 0.5)).floor() as i32;
        if i1 < 0 {
            i1 = 0;
        }
        let mut i2: i32 = (0.5 + deltafreq as f64 * (end as f64 - 0.5)).floor() as i32;
        if i2 > fft_size / 2 {
            i2 = fft_size / 2;
        }

        let bo: i32 = partition[i2 as usize];
        gd.bm[sfb as usize] = (partition[i1 as usize] + partition[i2 as usize]) / 2;
        gd.bo[sfb as usize] = bo;

        /* calculate how much of this band belongs to current scalefactor band */
        {
            let f_tmp: FLOAT = mdct_freq_frac * end as FLOAT;
            let mut bo_w: FLOAT =
                (f_tmp - b_frq[bo as usize]) / (b_frq[(bo + 1) as usize] - b_frq[bo as usize]);
            if bo_w < 0.0 {
                bo_w = 0.0;
            } else if bo_w > 1.0 {
                bo_w = 1.0;
            }
            gd.bo_weight[sfb as usize] = bo_w;
        }
        gd.mld[sfb as usize] = stereo_demask((mdct_freq_frac * start as FLOAT) as f64);
    }
}

/// Port of `compute_bark_values()` (psymodel.c): center bark
/// value and bark width of each partition band. The `.5` factors
/// are doubles, so those products/sums are `f64` rounded to
/// [`FLOAT`] on assignment, and the `freq2bark` arguments are
/// rounded to [`FLOAT`] on the call, exactly as C.
fn compute_bark_values(
    gd: &PsyConstCb2sb,
    mut sfreq: FLOAT,
    fft_size: i32,
    bval: &mut [FLOAT; CBANDS],
    bval_width: &mut [FLOAT; CBANDS],
) {
    /* compute bark values of each critical band */
    let ni: i32 = gd.npart;
    let mut j: i32 = 0;
    sfreq /= fft_size as FLOAT;
    for k in 0..ni {
        let w: i32 = gd.numlines[k as usize];

        let bark1: FLOAT = freq2bark(sfreq * j as FLOAT);
        let bark2: FLOAT = freq2bark(sfreq * (j + w - 1) as FLOAT);
        bval[k as usize] = (0.5 * (bark1 as f64 + bark2 as f64)) as FLOAT;

        // C: freq2bark(sfreq * (j - .5)) — sfreq * double, rounded
        // to FLOAT for the call.
        let bark1: FLOAT = freq2bark((sfreq as f64 * (j as f64 - 0.5)) as FLOAT);
        let bark2: FLOAT = freq2bark((sfreq as f64 * ((j + w) as f64 - 0.5)) as FLOAT);
        bval_width[k as usize] = bark2 - bark1;
        j += w;
    }
}

/// Port of `init_s3_values()` (psymodel.c): precompute the
/// spreading matrix from [`s3_func`], storing only the nonzero
/// range of each row in `s3` with its index range in `s3ind`.
/// Each row is normalized by `norm` so spreading does not change
/// the total energy. The C original allocates through `*p` and
/// returns -1 on allocation failure; the `Vec` here cannot fail
/// that way, so this always returns 0.
fn init_s3_values(
    s3_out: &mut Vec<FLOAT>,
    s3ind: &mut [[i32; 2]; CBANDS],
    npart: i32,
    bval: &[FLOAT; CBANDS],
    bval_width: &[FLOAT; CBANDS],
    norm: &[FLOAT; CBANDS],
) -> i32 {
    let mut s3 = [[0.0 as FLOAT; CBANDS]; CBANDS];
    /* s[i][j], the value of the spreading function, centered at
    band j (masker), for band i (maskee) */
    for i in 0..npart as usize {
        for j in 0..npart as usize {
            let v: FLOAT = s3_func(bval[i] - bval[j]) * bval_width[j];
            s3[i][j] = v * norm[i];
        }
    }
    let mut number_of_none_zero: i32 = 0;
    for i in 0..npart as usize {
        let mut j: i32 = 0;
        while j < npart {
            if s3[i][j as usize] > 0.0 {
                break;
            }
            j += 1;
        }
        s3ind[i][0] = j;

        let mut j: i32 = npart - 1;
        while j > 0 {
            if s3[i][j as usize] > 0.0 {
                break;
            }
            j -= 1;
        }
        s3ind[i][1] = j;
        number_of_none_zero += s3ind[i][1] - s3ind[i][0] + 1;
    }
    *s3_out = vec![0.0; number_of_none_zero as usize];

    let mut k: usize = 0;
    for i in 0..npart as usize {
        let mut j: i32 = s3ind[i][0];
        while j <= s3ind[i][1] {
            s3_out[k] = s3[i][j as usize];
            k += 1;
            j += 1;
        }
    }
    0
}

/// Port of `partition_ath()` (psymodel.c): the lowest absolute
/// threshold over the FFT lines of one partition, as an energy
/// over the whole partition, in FFT energy units.
fn partition_ath(
    cfg: &SessionConfig,
    sfreq: FLOAT,
    blksize: i32,
    first: i32,
    numlines: i32,
) -> f64 {
    let mut x: f64 = FLOAT_MAX as f64;
    for k in 0..numlines {
        // C: FLOAT const freq = sfreq * (first + k) / (1000.0 * blksize);
        let freq: FLOAT =
            ((sfreq * (first + k) as FLOAT) as f64 / (1000.0 * blksize as f64)) as FLOAT;
        let mut level: FLOAT = ATHformula(cfg, freq * 1000.0) - 20.0; /* scale to FFT units; dB */
        // C: level = pow(10., 0.1 * level); convert dB -> energy
        level = 10f64.powf(0.1 * level as f64) as FLOAT;
        level *= numlines as FLOAT;
        if x > level as f64 {
            x = level as f64;
        }
    }
    x
}

/// Port of `snr_between()` (psymodel.c): the signal-to-noise
/// ratio the spreading function is normalized to at one Bark
/// value — `snr_a` up to `bvl_a`, then a straight line to
/// `snr_b` at `bvl_b`. The interpolation is [`FLOAT`] arithmetic
/// assigned to a double, exactly as C.
fn snr_between(bval: FLOAT, snr_a: FLOAT, snr_b: FLOAT, bvl_a: FLOAT, bvl_b: FLOAT) -> f64 {
    let mut snr: f64 = snr_a as f64;
    if bval >= bvl_a {
        snr = (snr_b * (bval - bvl_a) / (bvl_b - bvl_a) + snr_a * (bvl_b - bval) / (bvl_b - bvl_a))
            as f64;
    }
    snr
}

/// Port of `init_psy_history()` (psymodel.c): set the history the
/// model keeps from granule to granule to its start values.
fn init_psy_history(psv: &mut PsyStateVar) {
    psv.blocktype_old[0] = NORM_TYPE; /* the vbr header is long blocks */
    psv.blocktype_old[1] = NORM_TYPE;

    for i in 0..4 {
        for j in 0..CBANDS {
            // C: 1e20 is a double literal assigned to FLOAT.
            psv.nb_l1[i][j] = 1e20 as FLOAT;
            psv.nb_l2[i][j] = 1e20 as FLOAT;
            psv.nb_s1[i][j] = 1.0;
            psv.nb_s2[i][j] = 1.0;
        }
        for sb in 0..SBMAX_l {
            psv.en[i].l[sb] = 1e20 as FLOAT;
            psv.thm[i].l[sb] = 1e20 as FLOAT;
        }
        for j in 0..3 {
            for sb in 0..SBMAX_s {
                psv.en[i].s[sb][j] = 1e20 as FLOAT;
                psv.thm[i].s[sb][j] = 1e20 as FLOAT;
            }
        }
        psv.last_attacks[i] = 0;
        for v in psv.last_en_subshort[i].iter_mut() {
            *v = 10.0;
        }
    }

    /* init. for loudness approx. */
    psv.loudness_sq_save[0] = 0.0;
    psv.loudness_sq_save[1] = 0.0;
}

/// Port of `init_attack_thresholds()` (psymodel.c): set the
/// attack thresholds — the caller's, or the defaults when the
/// configured values are negative. `NSATTACKTHRE` is a double
/// macro and `NSATTACKTHRE_S` an integer literal; both round to
/// [`FLOAT`] on assignment, exactly as C.
fn init_attack_thresholds(gd: &mut PsyConst, gfp: &LameGlobalFlags) {
    let mut x: f32 = gfp.attackthre;
    let mut y: f32 = gfp.attackthre_s;
    if x < 0.0 {
        x = NSATTACKTHRE as f32;
    }
    if y < 0.0 {
        y = NSATTACKTHRE_S as f32;
    }
    gd.attack_threshold[0] = x;
    gd.attack_threshold[1] = x;
    gd.attack_threshold[2] = x;
    gd.attack_threshold[3] = y;
}

/// Port of `partition_line_count()` (psymodel.c): how many
/// spectral lines the partitions cover. Debug-only in C
/// (`#ifndef NDEBUG`); kept for the debug assertions in
/// [`psymodel_init`] and for tests.
fn partition_line_count(part: &PsyConstCb2sb) -> i32 {
    let mut n: i32 = 0;
    for b in 0..part.npart {
        n += part.numlines[b as usize];
    }
    n
}

/// Port of `psymodel_init()` (psymodel.c, declared in
/// psymodel.h): build the per-session constant tables the model
/// needs — partition layouts for both transform sizes, spreading
/// matrices, minimum masking values, stereo demasking weights,
/// attack thresholds, ATH partition thresholds and equal-loudness
/// weights — and initialize the per-channel history. Returns 0
/// on success, non-zero if a table could not be allocated (the
/// `Vec` allocations here cannot fail that way; -1 is returned
/// only when `gfp.internal_flags` is `None`, a NULL dereference
/// in C). A second call is a no-op returning 0, as in C. The C
/// original takes `gfp` const and mutates through
/// `internal_flags`; here `gfp` is `&mut`. `ATH` is allocated if
/// absent (C assumes the caller allocated it), and `init_fft`
/// runs after the tables are stored rather than in the middle;
/// the window values it computes do not interact with the rest.
pub fn psymodel_init(gfp: &mut LameGlobalFlags) -> i32 {
    let mut gfc = match gfp.internal_flags.take() {
        Some(gfc) => gfc,
        None => return -1,
    };
    if gfc.cd_psy.is_some() {
        gfp.internal_flags = Some(gfc);
        return 0;
    }
    let mut cfg: SessionConfig = gfc.cfg;
    let scalefac_band = gfc.scalefac_band;
    let mut ath: Box<Ath> = gfc.ATH.take().unwrap_or_default();

    let bvl_a: FLOAT = 13.0;
    let bvl_b: FLOAT = 24.0;
    let snr_l_a: FLOAT = 0.0;
    let snr_l_b: FLOAT = 0.0;
    let snr_s_a: FLOAT = -8.25;
    let snr_s_b: FLOAT = -4.5;

    let mut bval = [0.0 as FLOAT; CBANDS];
    let mut bval_width = [0.0 as FLOAT; CBANDS];
    let mut norm = [0.0 as FLOAT; CBANDS];
    let sfreq: FLOAT = cfg.samplerate_out as FLOAT;

    let xav: FLOAT = 10.0;
    let xbv: FLOAT = 12.0;
    let minval_low: FLOAT = 0.0 - cfg.minval;

    let mut gd: Box<PsyConst> = Box::default();
    gd.force_short_block_calc = gfp.experimentalZ;

    init_psy_history(&mut gfc.sv_psy);

    /* now compute the psychoacoustic model specific constants */
    /* compute numlines, bo, bm, bval, bval_width, mld */
    init_numline(
        &mut gd.l,
        sfreq,
        BLKSIZE as i32,
        SAMPLES_PER_GRANULE as i32,
        SBMAX_l as i32,
        &scalefac_band.l,
    );
    debug_assert!(gd.l.npart < CBANDS as i32);
    compute_bark_values(&gd.l, sfreq, BLKSIZE as i32, &mut bval, &mut bval_width);

    /* compute the spreading function */
    for i in 0..gd.l.npart as usize {
        let snr: f64 = snr_between(bval[i], snr_l_a, snr_l_b, bvl_a, bvl_b);
        norm[i] = 10f64.powf(snr / 10.0) as FLOAT;
    }
    let i: i32 = init_s3_values(
        &mut gd.l.s3,
        &mut gd.l.s3ind,
        gd.l.npart,
        &bval,
        &bval_width,
        &norm,
    );
    if i != 0 {
        gfc.cfg = cfg;
        gfc.ATH = Some(ath);
        gfc.cd_psy = Some(gd);
        gfp.internal_flags = Some(gfc);
        return i;
    }

    /* compute long block specific values, ATH and MINVAL */
    let mut j: i32 = 0;
    for i in 0..gd.l.npart as usize {
        /* ATH */
        ath.cb_l[i] = partition_ath(&cfg, sfreq, BLKSIZE as i32, j, gd.l.numlines[i]) as FLOAT;
        j += gd.l.numlines[i];

        /* MINVAL: for low freq, the strength of the masking is
        limited by minval (an ISO MPEG1 thing). */
        // C: x = 20.0 * (bval[i] / xav - 1.0); the division is
        // FLOAT, the rest double.
        let mut x: f64 = 20.0 * ((bval[i] / xav) as f64 - 1.0);
        if x > 6.0 {
            x = 30.0;
        }
        if x < minval_low as f64 {
            x = minval_low as f64;
        }
        if cfg.samplerate_out < 44000 {
            x = 30.0;
        }
        x -= 8.0;
        gd.l.minval[i] = (10f64.powf(x / 10.0) * gd.l.numlines[i] as f64) as FLOAT;
    }

    /* do the same things for short blocks */
    init_numline(
        &mut gd.s,
        sfreq,
        BLKSIZE_s as i32,
        192,
        SBMAX_s as i32,
        &scalefac_band.s,
    );
    debug_assert!(gd.s.npart < CBANDS as i32);
    compute_bark_values(&gd.s, sfreq, BLKSIZE_s as i32, &mut bval, &mut bval_width);

    /* SNR formula. short block is normalized by SNR. */
    let mut j: i32 = 0;
    for i in 0..gd.s.npart as usize {
        let snr: f64 = snr_between(bval[i], snr_s_a, snr_s_b, bvl_a, bvl_b);
        norm[i] = 10f64.powf(snr / 10.0) as FLOAT;

        /* ATH */
        ath.cb_s[i] = partition_ath(&cfg, sfreq, BLKSIZE_s as i32, j, gd.s.numlines[i]) as FLOAT;
        j += gd.s.numlines[i];

        /* MINVAL */
        // C: x = 7.0 * (bval[i] / xbv - 1.0); FLOAT division,
        // then double.
        let mut x: f64 = 7.0 * ((bval[i] / xbv) as f64 - 1.0);
        if bval[i] > xbv {
            x *= 1.0 + (1.0 + x).ln() * 3.1;
        }
        if bval[i] < xbv {
            x *= 1.0 + (1.0 - x).ln() * 2.3;
        }
        if x > 6.0 {
            x = 30.0;
        }
        if x < minval_low as f64 {
            x = minval_low as f64;
        }
        if cfg.samplerate_out < 44000 {
            x = 30.0;
        }
        x -= 8.0;
        gd.s.minval[i] = (10f64.powf(x / 10.0) * gd.s.numlines[i] as f64) as FLOAT;
    }

    let i: i32 = init_s3_values(
        &mut gd.s.s3,
        &mut gd.s.s3ind,
        gd.s.npart,
        &bval,
        &bval_width,
        &norm,
    );
    if i != 0 {
        gfc.cfg = cfg;
        gfc.ATH = Some(ath);
        gfc.cd_psy = Some(gd);
        gfp.internal_flags = Some(gfc);
        return i;
    }

    init_mask_add_max_values();

    /* setup temporal masking */
    // C: gd->decay = exp(-LOG10 / (temporalmask_sustain_sec * sfreq / 192.0));
    gd.decay = (-LOG10 / (temporalmask_sustain_sec * sfreq as f64 / 192.0)).exp() as FLOAT;

    {
        let mut msfix: FLOAT = NS_MSFIX as FLOAT;
        if cfg.use_safe_joint_stereo != 0 {
            msfix = 1.0;
        }
        if (cfg.msfix as f64).abs() > 0.0 {
            msfix = cfg.msfix;
        }
        cfg.msfix = msfix;

        /* spread only from npart_l bands */
        for b in 0..gd.l.npart as usize {
            if gd.l.s3ind[b][1] > gd.l.npart - 1 {
                gd.l.s3ind[b][1] = gd.l.npart - 1;
            }
        }
    }

    /* prepare for ATH auto adjustment: decrease the ATH by
    12 dB per second */
    // C: frame_duration = (double) SAMPLES_PER_GRANULE * cfg->mode_gr / sfreq
    let frame_duration: f64 = SAMPLES_PER_GRANULE as f64 * cfg.mode_gr as f64 / sfreq as f64;
    ath.decay = 10f64.powf(-12.0 / 10.0 * frame_duration) as FLOAT;
    ath.adjust_factor = 0.01; /* minimum, for leading low loudness */
    ath.adjust_limit = 1.0; /* on lead, allow adjust up to maximum */

    debug_assert!(gd.l.bo[SBMAX_l - 1] <= gd.l.npart);
    debug_assert!(gd.s.bo[SBMAX_s - 1] <= gd.s.npart);

    if cfg.ATHtype != -1 {
        /* compute equal loudness weights (eql_w) */
        let freq_inc: FLOAT = cfg.samplerate_out as FLOAT / BLKSIZE as FLOAT;
        let mut eql_balance: FLOAT = 0.0;
        let mut freq: FLOAT = 0.0;
        for w in ath.eql_w.iter_mut() {
            /* convert ATH dB to relative power (not dB) */
            freq += freq_inc;
            // C: gfc->ATH->eql_w[i] = 1. / pow(10, ATHformula(cfg, freq) / 10);
            // ATHformula/10 is FLOAT division; pow and 1./ are double.
            *w = (1.0 / 10f64.powf((ATHformula(&cfg, freq) / 10.0) as f64)) as FLOAT;
            eql_balance += *w;
        }
        eql_balance = (1.0 / eql_balance as f64) as FLOAT;
        for i in (0..BLKSIZE / 2).rev() {
            /* scale weights */
            ath.eql_w[i] *= eql_balance;
        }
    }
    debug_assert_eq!(partition_line_count(&gd.s), HBLKSIZE_s as i32);
    debug_assert_eq!(partition_line_count(&gd.l), HBLKSIZE as i32);
    init_attack_thresholds(&mut gd, gfp);
    {
        let sk: [f32; 11] = [
            -7.4, -7.4, -7.4, -9.5, -7.4, -6.1, -5.5, -4.7, -4.7, -4.7, -4.7,
        ];
        let (sk_s, sk_l): (f32, f32) = if gfp.VBR_q < 4 {
            (sk[0], sk[0])
        } else {
            let v: f32 = sk[gfp.VBR_q as usize]
                + gfp.VBR_q_frac * (sk[gfp.VBR_q as usize] - sk[(gfp.VBR_q + 1) as usize]);
            (v, v)
        };
        let mut b: usize = 0;
        while b < gd.s.npart as usize {
            let m: f32 = (gd.s.npart - b as i32) as f32 / gd.s.npart as f32;
            gd.s.masking_lower[b] = 10f32.powf(sk_s * m * 0.1);
            b += 1;
        }
        while b < CBANDS {
            gd.s.masking_lower[b] = 1.0;
            b += 1;
        }
        let mut b: usize = 0;
        while b < gd.l.npart as usize {
            let m: f32 = (gd.l.npart - b as i32) as f32 / gd.l.npart as f32;
            gd.l.masking_lower[b] = 10f32.powf(sk_l * m * 0.1);
            b += 1;
        }
        while b < CBANDS {
            gd.l.masking_lower[b] = 1.0;
            b += 1;
        }
    }
    // C: memcpy(&gd->l_to_s, &gd->l, sizeof(gd->l_to_s));
    gd.l_to_s = gd.l.clone();
    init_numline(
        &mut gd.l_to_s,
        sfreq,
        BLKSIZE as i32,
        192,
        SBMAX_s as i32,
        &scalefac_band.s,
    );

    gfc.cfg = cfg;
    gfc.ATH = Some(ath);
    gfc.cd_psy = Some(gd);
    // C calls init_fft(gfc) mid-init; it only fills the windows.
    init_fft(&mut gfc);
    gfp.internal_flags = Some(gfc);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tab_invariants() {
        assert_eq!(tab.len(), tab_mask_add_delta.len());
        assert_eq!(tab[0], 1.0);
        // Non-increasing with tonality index.
        for i in 1..tab.len() {
            assert!(tab[i] <= tab[i - 1], "tab[{i}] > tab[{}]", i - 1);
            assert!(tab[i] > 0.0);
        }
        assert_eq!(mask_add_delta(0), 2);
        assert_eq!(mask_add_delta(8), -1);
    }

    #[test]
    fn mask_add_limits_match_expressions() {
        init_mask_add_max_values();
        // ma_max_i2 and ma_max_m are the same power of ten.
        assert_eq!(ma_max_i2.to_bits(), ma_max_m.to_bits());
        const { assert!(ma_max_i1 > 3.6 && ma_max_i1 < 3.7) };
    }

    #[test]
    fn psy_fast_log10f_approximates_log10() {
        for x in [0.001f32, 0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0, 1e6, 1e10] {
            let got = psy_fast_log10f(x);
            let want = x.log10();
            assert!(
                (got - want).abs() < 0.01,
                "psy_fast_log10f({x}) = {got}, log10 = {want}"
            );
        }
        assert!(psy_fast_log10f(1.0).abs() < 0.01);
    }

    #[test]
    fn mask_add_far_and_near() {
        // Dominant masker wins far, sum when comparable.
        assert_eq!(vbrpsy_mask_add_far(100.0, 1.0), 100.0);
        assert_eq!(vbrpsy_mask_add_far(2.0, 1.0), 3.0);
        assert_eq!(vbrpsy_mask_add_far(0.0, 0.0), 0.0);
        // Near: equal maskers get the largest boost (table2[0]).
        let boosted = vbrpsy_mask_add_near(1.0, 1.0);
        assert!(boosted > 2.0);
        assert!((boosted - 2.0 * 1.33352 * 1.33352).abs() < 1e-6);
        // Ratio beyond ma_max_i1: plain sum.
        assert_eq!(vbrpsy_mask_add_near(10.0, 1.0), 11.0);
        // Non-positive smaller masker: larger one unchanged.
        assert_eq!(vbrpsy_mask_add_near(5.0, 0.0), 5.0);
        assert_eq!(vbrpsy_mask_add_near(0.0, 5.0), 5.0);
    }

    #[test]
    fn ns_interp_endpoints_and_midpoint() {
        assert_eq!(NS_INTERP(4.0, 1.0, 1.0), 4.0);
        assert_eq!(NS_INTERP(4.0, 1.0, 2.0), 4.0);
        assert_eq!(NS_INTERP(4.0, 1.0, 0.0), 1.0);
        assert_eq!(NS_INTERP(4.0, 1.0, -1.0), 1.0);
        // Geometric mean at r = 0.5.
        assert!((NS_INTERP(4.0, 1.0, 0.5) - 2.0).abs() < 1e-6);
        assert_eq!(NS_INTERP(4.0, 0.0, 0.5), 0.0);
    }

    #[test]
    fn bound_threshold_limits() {
        // Peak-line limit: max * minval * avg_mask.
        assert_eq!(bound_threshold(100.0, 10.0, 0.5, 0.5, 1.0, 1000.0), 2.5);
        // Energy limit.
        assert_eq!(bound_threshold(100.0, 1e9, 1.0, 1.0, 1.0, 30.0), 30.0);
        // masking_lower > 1 applies before the energy limit...
        assert_eq!(bound_threshold(10.0, 1e9, 1.0, 1.0, 2.0, 15.0), 15.0);
        // ...masking_lower < 1 after it.
        assert_eq!(bound_threshold(100.0, 1e9, 1.0, 1.0, 0.5, 30.0), 15.0);
        // Under all limits: unchanged.
        assert_eq!(bound_threshold(1.0, 1e9, 1.0, 1.0, 1.0, 30.0), 1.0);
    }

    #[test]
    fn pecalc_silence_is_base() {
        let mr = IiiPsyRatio::default();
        assert_eq!(pecalc_l(&mr, 1.0), 1124.23 / 4.0);
        assert_eq!(pecalc_s(&mr, 1.0), 1236.28 / 4.0);
        // Energy above threshold raises PE.
        let mut mr = IiiPsyRatio::default();
        mr.thm.l[10] = 1.0;
        mr.en.l[10] = 100.0;
        assert!(pecalc_l(&mr, 1.0) > 1124.23 / 4.0);
        // Enormous ratio hits the cap term, still finite.
        mr.en.l[10] = 1e30;
        let pe = pecalc_l(&mr, 1.0);
        assert!(pe.is_finite() && pe > 1124.23 / 4.0);
    }

    #[test]
    fn loudness_zero_and_positive() {
        let energy = [0.0 as FLOAT; HBLKSIZE];
        let eql_w = [1.0 as FLOAT; BLKSIZE / 2];
        assert_eq!(psycho_loudness_approx(&energy, &eql_w), 0.0);
        let energy = [1.0 as FLOAT; HBLKSIZE];
        let v = psycho_loudness_approx(&energy, &eql_w);
        // 512 * VO_SCALE.
        let want = (512.0f64 * VO_SCALE) as FLOAT;
        assert_eq!(v, want);
    }

    #[test]
    fn power_spectrum_and_ms_from_lr() {
        let mut w = [0.0 as FLOAT; 8];
        w[0] = 2.0;
        w[1] = 3.0;
        w[7] = 4.0; // imaginary part of line 1
        w[4] = 5.0;
        let mut e = [0.0 as FLOAT; 5];
        power_spectrum(&w, &mut e, 8);
        assert_eq!(e[0], 4.0);
        assert_eq!(e[1], (9.0 + 16.0) * 0.5);
        assert_eq!(e[4], 25.0);

        let mut l = [2.0 as FLOAT; 4];
        let mut r = [0.0 as FLOAT; 4];
        ms_from_lr(&mut l, &mut r, 4);
        // (2+0)/sqrt(2) = sqrt(2); (2-0)/sqrt(2) = sqrt(2).
        for i in 0..4 {
            assert!((l[i] - std::f32::consts::SQRT_2).abs() < 1e-6);
            assert!((r[i] - std::f32::consts::SQRT_2).abs() < 1e-6);
        }
    }

    #[test]
    fn s3_func_shape() {
        // Peak near zero distance, decays both ways, zero far below.
        let peak = s3_func(0.0);
        assert!(peak > 0.0);
        assert!(s3_func(1.0) < peak);
        assert!(s3_func(-1.0) < peak);
        // Masking reaches further up than down: at +2 bark the
        // value exceeds that at -2 bark.
        assert!(s3_func(2.0) > s3_func(-2.0));
        assert_eq!(s3_func(-30.0), 0.0);
        for bark in [-5.0f32, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0, 10.0] {
            assert!(s3_func(bark) >= 0.0);
        }
    }

    #[test]
    fn stereo_demask_range_and_monotonic() {
        let lo = stereo_demask(20.0);
        let mid = stereo_demask(1000.0);
        let hi = stereo_demask(16000.0);
        assert!(lo > 0.0 && lo < mid && mid < hi);
        // Saturates at 10^(1.25*2 - 2.5) = 1 for high frequencies.
        assert!(hi <= 1.0);
        assert!((stereo_demask(20000.0) - 1.0).abs() < 0.05);
    }

    #[test]
    fn snr_between_endpoints() {
        assert_eq!(snr_between(0.0, -8.25, -4.5, 13.0, 24.0), -8.25);
        assert_eq!(snr_between(13.0, -8.25, -4.5, 13.0, 24.0), -8.25);
        let at_end = snr_between(24.0, -8.25, -4.5, 13.0, 24.0);
        assert!((at_end - -4.5).abs() < 1e-6);
        let mid = snr_between(18.5, -8.25, -4.5, 13.0, 24.0);
        assert!(mid > -8.25 && mid < -4.5);
    }

    #[test]
    fn partition_ath_positive() {
        let cfg = SessionConfig::default();
        let v = partition_ath(&cfg, 44100.0, BLKSIZE as i32, 10, 8);
        assert!(v > 0.0 && v.is_finite());
    }

    #[test]
    fn init_numline_long_44100() {
        // MPEG-1 44.1 kHz long scalefactor band boundaries.
        let scalepos: [i32; 1 + SBMAX_l] = [
            0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 332,
            395, 576,
        ];
        let mut gd = PsyConstCb2sb::default();
        init_numline(
            &mut gd,
            44100.0,
            BLKSIZE as i32,
            SAMPLES_PER_GRANULE as i32,
            SBMAX_l as i32,
            &scalepos,
        );
        assert_eq!(gd.n_sb, SBMAX_l as i32);
        assert!(gd.npart > 0 && gd.npart < CBANDS as i32);
        assert_eq!(partition_line_count(&gd), HBLKSIZE as i32);
        for b in 0..gd.npart as usize {
            assert!(gd.numlines[b] > 0);
            assert!(gd.rnumlines[b] > 0.0);
            assert!(gd.mld_cb[b] > 0.0 && gd.mld_cb[b] <= 1.0);
        }
        for sfb in 0..SBMAX_l {
            assert!(gd.bo[sfb] >= 0 && gd.bo[sfb] <= gd.npart);
            assert!(gd.bo_weight[sfb] >= 0.0 && gd.bo_weight[sfb] <= 1.0);
        }
        // bo is non-decreasing across scalefactor bands.
        for sfb in 1..SBMAX_l {
            assert!(gd.bo[sfb] >= gd.bo[sfb - 1]);
        }
    }

    #[test]
    fn init_numline_short_44100() {
        // MPEG-1 44.1 kHz short scalefactor band boundaries.
        let scalepos: [i32; 1 + SBMAX_s] = [0, 4, 8, 12, 16, 22, 30, 40, 52, 66, 84, 106, 136, 192];
        let mut gd = PsyConstCb2sb::default();
        init_numline(
            &mut gd,
            44100.0,
            BLKSIZE_s as i32,
            192,
            SBMAX_s as i32,
            &scalepos,
        );
        assert_eq!(gd.n_sb, SBMAX_s as i32);
        assert_eq!(partition_line_count(&gd), HBLKSIZE_s as i32);
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn convert_partition_identity_split() {
        // Two scalefactor bands, three partitions; bo = [0, 2]
        // with weights 0.5 and 1.0.
        let mut gd = PsyConstCb2sb::default();
        gd.n_sb = 2;
        gd.npart = 3;
        gd.bo[0] = 0;
        gd.bo[1] = 2;
        gd.bo_weight[0] = 0.5;
        gd.bo_weight[1] = 1.0;
        let eb = [10.0 as FLOAT, 20.0, 40.0];
        let thr = [1.0 as FLOAT, 2.0, 4.0];
        let mut enn = [0.0 as FLOAT; 2];
        let mut thm = [0.0 as FLOAT; 2];
        convert_partition2scalefac(&gd, &eb, &thr, &mut enn, &mut thm);
        // Band 0: half of partition 0. Band 1: other half of 0,
        // all of 1, all of 2 (transition at b == npart - 1... the
        // loop accumulates partitions 1..2 then splits 2 by
        // bo_weight[1] = 1).
        assert_eq!(enn[0], 5.0);
        assert_eq!(thm[0], 0.5);
        assert_eq!(enn[1], 5.0 + 20.0 + 40.0);
        assert_eq!(thm[1], 0.5 + 2.0 + 4.0);
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn calc_energy_and_mask_index_flat() {
        let mut gd = PsyConstCb2sb::default();
        gd.npart = 4;
        for b in 0..4 {
            gd.numlines[b] = 4;
            gd.rnumlines[b] = 0.25;
        }
        let fftenergy = [2.0 as FLOAT; 16];
        let mut eb = [0.0 as FLOAT; CBANDS];
        let mut max = [0.0 as FLOAT; CBANDS];
        let mut avg = [0.0 as FLOAT; CBANDS];
        calc_energy(&gd, &fftenergy, &mut eb, &mut max, &mut avg);
        for b in 0..4 {
            assert_eq!(eb[b], 8.0);
            assert_eq!(max[b], 2.0);
            assert_eq!(avg[b], 2.0);
        }
        let mut mask_idx = [0u8; CBANDS];
        calc_mask_index(&gd, &max, &avg, &mut mask_idx);
        // Flat spectrum: peak == mean, tonality index 0 (noise-like
        // end is index 0 in this table's convention: a == 0).
        assert!(mask_idx[..4].iter().all(|&v| v == 0));
        // Silence: index 0 as well.
        let zero = [0.0 as FLOAT; CBANDS];
        calc_mask_index(&gd, &zero, &zero, &mut mask_idx);
        assert!(mask_idx[..4].iter().all(|&v| v == 0));
    }

    #[test]
    fn init_psy_history_values() {
        let mut psv = PsyStateVar::default();
        init_psy_history(&mut psv);
        assert_eq!(psv.blocktype_old, [NORM_TYPE, NORM_TYPE]);
        assert_eq!(psv.nb_l1[0][0], 1e20 as FLOAT);
        assert_eq!(psv.nb_s1[3][CBANDS - 1], 1.0);
        assert_eq!(psv.en[0].l[0], 1e20 as FLOAT);
        assert_eq!(psv.thm[0].s[0][2], 1e20 as FLOAT);
        assert_eq!(psv.last_en_subshort[0][8], 10.0);
        assert_eq!(psv.loudness_sq_save, [0.0, 0.0]);
    }

    #[test]
    fn psymodel_init_builds_tables() {
        let mut gfp = LameGlobalFlags::default();
        let mut gfc = Box::new(LameInternalFlags::default());
        gfc.cfg.samplerate_out = 44100;
        gfc.cfg.mode_gr = 2;
        gfc.scalefac_band.l = [
            0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 332,
            395, 576,
        ];
        gfc.scalefac_band.s = [0, 4, 8, 12, 16, 22, 30, 40, 52, 66, 84, 106, 136, 192];
        gfp.internal_flags = Some(gfc);
        gfp.attackthre = -1.0;
        gfp.attackthre_s = -1.0;
        assert_eq!(psymodel_init(&mut gfp), 0);
        // Second call is a no-op.
        assert_eq!(psymodel_init(&mut gfp), 0);
        let gfc = gfp.internal_flags.as_deref().expect("internal_flags");
        let cd_psy = gfc.cd_psy.as_deref().expect("cd_psy");
        assert!(cd_psy.l.npart > 0 && cd_psy.l.npart < CBANDS as i32);
        assert!(cd_psy.s.npart > 0 && cd_psy.s.npart < CBANDS as i32);
        assert!(!cd_psy.l.s3.is_empty());
        assert!(!cd_psy.s.s3.is_empty());
        assert_eq!(cd_psy.attack_threshold[0], NSATTACKTHRE as FLOAT);
        assert_eq!(cd_psy.attack_threshold[3], NSATTACKTHRE_S as FLOAT);
        assert!(cd_psy.decay > 0.0 && cd_psy.decay < 1.0);
        // msfix defaulted by init.
        assert_eq!(gfc.cfg.msfix, NS_MSFIX as FLOAT);
        let ath = gfc.ATH.as_deref().expect("ATH");
        assert!(ath.cb_l[0] > 0.0);
        assert!(ath.eql_w.iter().all(|&w| w >= 0.0));
        let sum: FLOAT = ath.eql_w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "eql_w sum {sum}");
        // masking_lower within (0, 1].
        for &v in &cd_psy.l.masking_lower[..cd_psy.l.npart as usize] {
            assert!(v > 0.0 && v <= 1.0);
        }
    }
}
