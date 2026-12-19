//! Port of `libmp3lame/quantize_pvt.c` and the table/inline-helper
//! parts of `quantize_pvt.h`: scalefactor band tables, the
//! precomputed power tables, ATH computation, bit allocation
//! (`on_pe`/`reduce_side`), `calc_xmin` and `calc_noise`.
//! Copyright (c) 1999-2002 Takehiro Tominaga, (c) 2000-2012
//! Robert Hegemann, (c) 2001 Naoki Shibata, (c) 2002-2005 Gabriel
//! Bouvigne; FLAME modifications 2026-12-04/05/16 (near-mono side
//! reduction, HF masking cap, fast log2/exp2 in `athAdjust`).
//! LGPL-2.0-or-later, same as the C source.
//!
//! Deviations, values unchanged:
//! - The C globals `pow20`/`ipow20`/`pow43`/`adj43`, filled by
//!   `iteration_init`, are `LazyLock` tables built with the same
//!   formulas; `iteration_init` forces them so the timing matches.
//!   (`TAKEHIRO_IEEE754_HACK` is 0 in the reference build, so the
//!   `adj43asm` variant is not ported.)
//! - `set_pinfo` is not ported: it only fills `plotting_data` for
//!   the frame analyzer, which is out of scope (PORTING.md;
//!   `PlottingData` is an opaque stub). `set_frame_pinfo` keeps its
//!   signature as a no-op; the `calc_xmin` side effects `set_pinfo`
//!   would have repeated (`max_nonzero_coeff`,
//!   `energy_above_cutoff`) are already produced by the quantize
//!   path's own `calc_xmin` call with the same inputs.
//! - C `assert` becomes `debug_assert!`; C pointer walks over
//!   `l3_xmin`/`distort` become slice indexing.

use std::sync::LazyLock;

use crate::quantize::init_xrpow_core_init;
use crate::reservoir::ResvMaxBits;
use crate::takehiro::huffman_init;
use crate::types::*;
use crate::util::{fast_log10, ATHformula};

/// Port of `NSATHSCALE` (quantize_pvt.c).
const NSATHSCALE: i32 = 100;

/// Port of `nr_of_sfb_block` (quantize_pvt.c): MPEG-2 scalefactor
/// partitioning, indexed [table_number][row_in_table][column].
#[allow(non_upper_case_globals)]
pub static nr_of_sfb_block: [[[i32; 4]; 3]; 6] = [
    [[6, 5, 5, 5], [9, 9, 9, 9], [6, 9, 9, 9]],
    [[6, 5, 7, 3], [9, 9, 12, 6], [6, 9, 12, 6]],
    [[11, 10, 0, 0], [18, 18, 0, 0], [15, 18, 0, 0]],
    [[7, 7, 7, 0], [12, 12, 12, 0], [6, 15, 12, 0]],
    [[6, 6, 6, 3], [12, 9, 9, 6], [6, 12, 9, 6]],
    [[8, 8, 5, 0], [15, 12, 9, 0], [6, 18, 9, 0]],
];

/// Port of `pretab` (quantize_pvt.c): Table B.6 layer III
/// preemphasis.
#[allow(non_upper_case_globals)]
pub static pretab: [i32; SBMAX_l] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2, 0,
];

/// Port of `sfBandIndex` (quantize_pvt.c): MPEG-1 Table B.8 and
/// MPEG-2 Table B.1 scalefactor band boundaries, indexed by
/// sampling frequency index + version * 3.
#[allow(non_upper_case_globals)]
pub static sfBandIndex: [ScalefacStruct; 9] = [
    ScalefacStruct {
        // Table B.2.b: 22.05 kHz
        l: [
            0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396,
            464, 522, 576,
        ],
        s: [0, 4, 8, 12, 18, 24, 32, 42, 56, 74, 100, 132, 174, 192],
        psfb21: [0; 1 + PSFB21],
        psfb12: [0; 1 + PSFB12],
    },
    ScalefacStruct {
        // Table B.2.c: 24 kHz (docs: 332; mpg123 broken: 330)
        l: [
            0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 332, 394,
            464, 540, 576,
        ],
        s: [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 136, 180, 192],
        psfb21: [0; 1 + PSFB21],
        psfb12: [0; 1 + PSFB12],
    },
    ScalefacStruct {
        // Table B.2.a: 16 kHz
        l: [
            0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396,
            464, 522, 576,
        ],
        s: [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192],
        psfb21: [0; 1 + PSFB21],
        psfb12: [0; 1 + PSFB12],
    },
    ScalefacStruct {
        // Table B.8.b: 44.1 kHz
        l: [
            0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342,
            418, 576,
        ],
        s: [0, 4, 8, 12, 16, 22, 30, 40, 52, 66, 84, 106, 136, 192],
        psfb21: [0; 1 + PSFB21],
        psfb12: [0; 1 + PSFB12],
    },
    ScalefacStruct {
        // Table B.8.c: 48 kHz
        l: [
            0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330,
            384, 576,
        ],
        s: [0, 4, 8, 12, 16, 22, 28, 38, 50, 64, 80, 100, 126, 192],
        psfb21: [0; 1 + PSFB21],
        psfb12: [0; 1 + PSFB12],
    },
    ScalefacStruct {
        // Table B.8.a: 32 kHz
        l: [
            0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 82, 102, 126, 156, 194, 240, 296, 364,
            448, 550, 576,
        ],
        s: [0, 4, 8, 12, 16, 22, 30, 42, 58, 78, 104, 138, 180, 192],
        psfb21: [0; 1 + PSFB21],
        psfb12: [0; 1 + PSFB12],
    },
    ScalefacStruct {
        // MPEG-2.5 11.025 kHz
        l: [
            0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396,
            464, 522, 576,
        ],
        s: [
            0,
            12 / 3,
            24 / 3,
            36 / 3,
            54 / 3,
            78 / 3,
            108 / 3,
            144 / 3,
            186 / 3,
            240 / 3,
            312 / 3,
            402 / 3,
            522 / 3,
            576 / 3,
        ],
        psfb21: [0; 1 + PSFB21],
        psfb12: [0; 1 + PSFB12],
    },
    ScalefacStruct {
        // MPEG-2.5 12 kHz
        l: [
            0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396,
            464, 522, 576,
        ],
        s: [
            0,
            12 / 3,
            24 / 3,
            36 / 3,
            54 / 3,
            78 / 3,
            108 / 3,
            144 / 3,
            186 / 3,
            240 / 3,
            312 / 3,
            402 / 3,
            522 / 3,
            576 / 3,
        ],
        psfb21: [0; 1 + PSFB21],
        psfb12: [0; 1 + PSFB12],
    },
    ScalefacStruct {
        // MPEG-2.5 8 kHz
        l: [
            0, 12, 24, 36, 48, 60, 72, 88, 108, 132, 160, 192, 232, 280, 336, 400, 476, 566, 568,
            570, 572, 574, 576,
        ],
        s: [
            0,
            24 / 3,
            48 / 3,
            72 / 3,
            108 / 3,
            156 / 3,
            216 / 3,
            288 / 3,
            372 / 3,
            480 / 3,
            486 / 3,
            492 / 3,
            498 / 3,
            576 / 3,
        ],
        psfb21: [0; 1 + PSFB21],
        psfb12: [0; 1 + PSFB12],
    },
];

/// Port of `pow43` (quantize_pvt.c): `pow43[i] = pow((FLOAT) i,
/// 4.0 / 3.0)` in double, truncated to `FLOAT` on store, as C's
/// `iteration_init` fills it.
#[allow(non_upper_case_globals)]
pub static pow43: LazyLock<[FLOAT; PRECALC_SIZE]> = LazyLock::new(|| {
    let mut table = [0.0 as FLOAT; PRECALC_SIZE];
    for (i, entry) in table.iter_mut().enumerate().skip(1) {
        *entry = ((i as FLOAT) as f64).powf(4.0 / 3.0) as FLOAT;
    }
    table
});

/// Port of `adj43` (quantize_pvt.c): `adj43[i] = (i + 1) -
/// pow(0.5 * (pow43[i] + pow43[i + 1]), 0.75)`, last entry 0.5.
/// The `pow43` sum is `FLOAT` arithmetic in C; the rest is double.
#[allow(non_upper_case_globals)]
pub static adj43: LazyLock<[FLOAT; PRECALC_SIZE]> = LazyLock::new(|| {
    let pow43_table = &*pow43;
    let mut table = [0.0 as FLOAT; PRECALC_SIZE];
    for i in 0..PRECALC_SIZE - 1 {
        let sum = pow43_table[i] + pow43_table[i + 1];
        table[i] = ((i + 1) as f64 - (0.5 * sum as f64).powf(0.75)) as FLOAT;
    }
    table[PRECALC_SIZE - 1] = 0.5;
    table
});

/// Port of `ipow20` (quantize_pvt.c): `ipow20[i] = pow(2.0, (i -
/// GLOBAL_GAIN_UNITY) * -0.1875)` in double, truncated to `FLOAT`.
#[allow(non_upper_case_globals)]
pub static ipow20: LazyLock<[FLOAT; Q_MAX]> = LazyLock::new(|| {
    let mut table = [0.0 as FLOAT; Q_MAX];
    for (i, entry) in table.iter_mut().enumerate() {
        *entry = (2.0f64).powf((i as i32 - GLOBAL_GAIN_UNITY) as f64 * -0.1875) as FLOAT;
    }
    table
});

/// Port of `pow20` (quantize_pvt.c): `pow20[i] = pow(2.0, (i -
/// GLOBAL_GAIN_UNITY - Q_MAX2) * 0.25)` in double, truncated to
/// `FLOAT`.
#[allow(non_upper_case_globals)]
pub static pow20: LazyLock<[FLOAT; Q_MAX + Q_MAX2 + 1]> = LazyLock::new(|| {
    let mut table = [0.0 as FLOAT; Q_MAX + Q_MAX2 + 1];
    for (i, entry) in table.iter_mut().enumerate() {
        *entry =
            (2.0f64).powf((i as i32 - GLOBAL_GAIN_UNITY - Q_MAX2 as i32) as f64 * 0.25) as FLOAT;
    }
    table
});

/// Port of `sfb_quant_step()` (quantize_pvt.h): the quantizer step
/// of scalefactor band `sfb` — global gain less the band's
/// scalefactor (with preemphasis) scaled by 2 or 4, less 8 times
/// the subblock gain of the band's window.
pub fn sfb_quant_step(gi: &GrInfo, sfb: i32) -> i32 {
    gi.quant.global_gain
        - (gi.quant.scalefac[sfb as usize]
            + if gi.quant.preflag != 0 {
                pretab[sfb as usize]
            } else {
                0
            })
            * (1 << (gi.quant.scalefac_scale + 1))
        - gi.quant.subblock_gain[gi.granule.window[sfb as usize] as usize] * 8
}

/// Port of `POW20()` (quantize_pvt.h): quantizer step size of step
/// `x`, 2^((x - 210) / 4), from the `pow20` table. `x` ranges
/// -Q_MAX2 to Q_MAX - 1.
#[allow(non_snake_case)]
pub fn POW20(x: i32) -> FLOAT {
    debug_assert!(0 <= x + Q_MAX2 as i32 && x < Q_MAX as i32);
    pow20[(x + Q_MAX2 as i32) as usize]
}

/// Port of `IPOW20()` (quantize_pvt.h): the factor the quantizer
/// applies at global gain `x`, 2^(-(x - 210) * 3 / 16), from the
/// `ipow20` table. `x` ranges 0 to Q_MAX - 1.
#[allow(non_snake_case)]
pub fn IPOW20(x: i32) -> FLOAT {
    debug_assert!(0 <= x && x < Q_MAX as i32);
    ipow20[x as usize]
}

/// Port of `ATHmdct()` (quantize_pvt.c): ATH at frequency `f`
/// (kHz), rescaled for MDCT energy units.
#[allow(non_snake_case)]
fn ATHmdct(cfg: &SessionConfig, f: FLOAT) -> FLOAT {
    let mut ath = ATHformula(cfg, f);
    if cfg.ATHfixpoint > 0.0 {
        ath -= cfg.ATHfixpoint;
    } else {
        ath -= NSATHSCALE as FLOAT;
    }
    ath += cfg.ATH_offset_db;
    /* modify the MDCT scaling for the ATH and convert to energy */
    ath = 10.0f32.powf(ath * 0.1);
    ath
}

/// Port of `ath_band_min()` (quantize_pvt.c): the lowest absolute
/// threshold over the MDCT lines `start..end` of one band;
/// `half_block` is the number of lines of the block (576 long,
/// 192 short).
fn ath_band_min(
    cfg: &SessionConfig,
    start: i32,
    end: i32,
    samp_freq: FLOAT,
    half_block: i32,
) -> FLOAT {
    let mut ath = FLOAT_MAX;
    let mut i = start;
    while i < end {
        let freq = i as FLOAT * samp_freq / (2 * half_block) as FLOAT;
        let ath_f = ATHmdct(cfg, freq); /* freq in kHz */
        ath = Min(ath, ath_f);
        i += 1;
    }
    ath
}

/// Port of `compute_ath()` (quantize_pvt.c): fill the per-band ATH
/// tables in `gfc.ATH`. C dereferences `gfc->ATH` unconditionally
/// (allocated by `lame_init_params`); here a missing table is a
/// no-op instead of a crash.
fn compute_ath(gfc: &mut LameInternalFlags) {
    let samp_freq = gfc.cfg.samplerate_out as FLOAT;
    let no_ath = gfc.cfg.noATH;
    let Some(ath) = gfc.ATH.as_deref_mut() else {
        return;
    };
    let cfg = &gfc.cfg;
    let scalefac_band = &gfc.scalefac_band;

    let mut sfb = 0;
    while sfb < SBMAX_l as i32 {
        let start = scalefac_band.l[sfb as usize];
        let end = scalefac_band.l[sfb as usize + 1];
        ath.l[sfb as usize] = ath_band_min(cfg, start, end, samp_freq, SAMPLES_PER_GRANULE as i32);
        sfb += 1;
    }
    let mut sfb = 0;
    while sfb < PSFB21 as i32 {
        let start = scalefac_band.psfb21[sfb as usize];
        let end = scalefac_band.psfb21[sfb as usize + 1];
        ath.psfb21[sfb as usize] =
            ath_band_min(cfg, start, end, samp_freq, SAMPLES_PER_GRANULE as i32);
        sfb += 1;
    }
    let mut sfb = 0;
    while sfb < SBMAX_s as i32 {
        let start = scalefac_band.s[sfb as usize];
        let end = scalefac_band.s[sfb as usize + 1];
        ath.s[sfb as usize] = ath_band_min(cfg, start, end, samp_freq, 192);
        ath.s[sfb as usize] *= (end - start) as FLOAT;
        sfb += 1;
    }
    let mut sfb = 0;
    while sfb < PSFB12 as i32 {
        let start = scalefac_band.psfb12[sfb as usize];
        let end = scalefac_band.psfb12[sfb as usize + 1];
        ath.psfb12[sfb as usize] = ath_band_min(cfg, start, end, samp_freq, 192);
        /*not sure about the following */
        ath.psfb12[sfb as usize] *= (scalefac_band.s[13] - scalefac_band.s[12]) as FLOAT;
        sfb += 1;
    }

    /*  no-ATH mode: reduce ATH to -200 dB */
    if no_ath != 0 {
        ath.l = [1e-20; SBMAX_l];
        ath.psfb21 = [1e-20; PSFB21];
        ath.s = [1e-20; SBMAX_s];
        ath.psfb12 = [1e-20; PSFB12];
    }

    /*  work in progress, don't rely on it too much */
    ath.floor = (10.0 * (ATHmdct(cfg, -1.0) as f64).log10()) as FLOAT;
}

/// Port of `payload_long` (quantize_pvt.c).
#[allow(non_upper_case_globals)]
static payload_long: [[f32; 4]; 2] = [
    [-0.000, -0.000, -0.000, 0.000],
    [-0.500, -0.250, -0.025, 0.500],
];

/// Port of `payload_short` (quantize_pvt.c).
#[allow(non_upper_case_globals)]
static payload_short: [[f32; 4]; 2] = [
    [-0.000, -0.000, -0.000, 0.000],
    [-2.000, -1.000, -0.050, 0.500],
];

/// Port of `iteration_init()` (quantize_pvt.c): one-time setup for
/// the iteration loop — ATH tables, power tables, Huffman and
/// xrpow dispatch, and the long/short band adjustment factors.
pub fn iteration_init(gfc: &mut LameInternalFlags) {
    if gfc.iteration_init_init == 0 {
        gfc.iteration_init_init = 1;

        gfc.l3_side.main_data_begin = 0;
        compute_ath(gfc);

        // C fills pow43/adj43/ipow20/pow20 here; the LazyLock
        // tables build themselves with the same formulas, forced
        // now to keep the timing.
        let _ = &*pow43;
        let _ = &*adj43;
        let _ = &*ipow20;
        let _ = &*pow20;

        huffman_init(gfc);
        init_xrpow_core_init(gfc);

        let sel = 1; /* RH: all modes like vbr-new */
        let adjust_bass_db = gfc.cfg.adjust_bass_db;
        let adjust_alto_db = gfc.cfg.adjust_alto_db;
        let adjust_treble_db = gfc.cfg.adjust_treble_db;
        let adjust_sfb21_db = gfc.cfg.adjust_sfb21_db;

        /* long */
        let mut i = 0;
        let mut db = adjust_bass_db + payload_long[sel][0];
        let mut adjust = 10.0f32.powf(db * 0.1);
        while i <= 6 {
            gfc.sv_qnt.longfact[i as usize] = adjust;
            i += 1;
        }
        db = adjust_alto_db + payload_long[sel][1];
        adjust = 10.0f32.powf(db * 0.1);
        while i <= 13 {
            gfc.sv_qnt.longfact[i as usize] = adjust;
            i += 1;
        }
        db = adjust_treble_db + payload_long[sel][2];
        adjust = 10.0f32.powf(db * 0.1);
        while i <= 20 {
            gfc.sv_qnt.longfact[i as usize] = adjust;
            i += 1;
        }
        db = adjust_sfb21_db + payload_long[sel][3];
        adjust = 10.0f32.powf(db * 0.1);
        while i < SBMAX_l as i32 {
            gfc.sv_qnt.longfact[i as usize] = adjust;
            i += 1;
        }

        /* short */
        let mut i = 0;
        let mut db = adjust_bass_db + payload_short[sel][0];
        let mut adjust = 10.0f32.powf(db * 0.1);
        while i <= 2 {
            gfc.sv_qnt.shortfact[i as usize] = adjust;
            i += 1;
        }
        db = adjust_alto_db + payload_short[sel][1];
        adjust = 10.0f32.powf(db * 0.1);
        while i <= 6 {
            gfc.sv_qnt.shortfact[i as usize] = adjust;
            i += 1;
        }
        db = adjust_treble_db + payload_short[sel][2];
        adjust = 10.0f32.powf(db * 0.1);
        while i <= 11 {
            gfc.sv_qnt.shortfact[i as usize] = adjust;
            i += 1;
        }
        db = adjust_sfb21_db + payload_short[sel][3];
        adjust = 10.0f32.powf(db * 0.1);
        while i < SBMAX_s as i32 {
            gfc.sv_qnt.shortfact[i as usize] = adjust;
            i += 1;
        }
    }
}

/// Port of `bits_in_range()` (quantize_pvt.c): a bit count computed
/// in floating point, truncated toward zero and clamped to
/// `[lo, hi]` (limited before conversion, as C does).
pub fn bits_in_range(bits: FLOAT, lo: i32, hi: i32) -> i32 {
    if bits >= hi as FLOAT {
        return hi;
    }
    if bits > lo as FLOAT {
        return bits as i32;
    }
    lo
}

/// Port of `on_pe()` (quantize_pvt.c): allocate bits among the
/// channels of granule `gr` based on perceptual entropy `pe`;
/// returns the maximum allowed bits for the granule.
pub fn on_pe(
    gfc: &mut LameInternalFlags,
    pe: &[[FLOAT; 2]; 2],
    targ_bits: &mut [i32; 2],
    mean_bits: i32,
    gr: i32,
    gr0_spent: i32,
) -> i32 {
    let channels_out = gfc.cfg.channels_out;
    let mut extra_bits = 0;
    let mut tbits = 0;
    let mut add_bits = [0; 2];

    /* allocate targ_bits for granule */
    ResvMaxBits(gfc, mean_bits, &mut tbits, &mut extra_bits, gr0_spent);
    let mut max_bits = tbits + extra_bits;
    if max_bits > MAX_BITS_PER_GRANULE {
        /* hard limit per granule */
        max_bits = MAX_BITS_PER_GRANULE;
    }

    let mut bits = 0;
    let mut ch = 0;
    while ch < channels_out {
        /* allocate bits for each channel */
        targ_bits[ch as usize] = Min(MAX_BITS_PER_CHANNEL, tbits / channels_out);

        /* at most increase bits by 1.5*average; the C expression is
        FLOAT up to the division, then double */
        add_bits[ch as usize] = bits_in_range(
            ((targ_bits[ch as usize] as FLOAT * pe[gr as usize][ch as usize]) as f64 / 700.0
                - targ_bits[ch as usize] as f64) as FLOAT,
            0,
            mean_bits * 3 / 4,
        );

        if add_bits[ch as usize] + targ_bits[ch as usize] > MAX_BITS_PER_CHANNEL {
            add_bits[ch as usize] = Max(0, MAX_BITS_PER_CHANNEL - targ_bits[ch as usize]);
        }

        bits += add_bits[ch as usize];
        ch += 1;
    }
    if bits > extra_bits && bits > 0 {
        let mut ch = 0;
        while ch < channels_out {
            add_bits[ch as usize] = extra_bits * add_bits[ch as usize] / bits;
            ch += 1;
        }
    }

    let mut ch = 0;
    while ch < channels_out {
        targ_bits[ch as usize] += add_bits[ch as usize];
        extra_bits -= add_bits[ch as usize];
        ch += 1;
    }
    let _ = extra_bits; /* C keeps decrementing it; unread after */

    let mut bits = 0;
    let mut ch = 0;
    while ch < channels_out {
        bits += targ_bits[ch as usize];
        ch += 1;
    }
    if bits > MAX_BITS_PER_GRANULE {
        let mut sum = 0;
        let mut ch = 0;
        while ch < channels_out {
            targ_bits[ch as usize] *= MAX_BITS_PER_GRANULE;
            targ_bits[ch as usize] /= bits;
            sum += targ_bits[ch as usize];
            ch += 1;
        }
        debug_assert!(sum <= MAX_BITS_PER_GRANULE);
    }

    max_bits
}

/// Port of `reduce_side()` (quantize_pvt.c): move bits from the
/// side channel to the mid channel according to the side/mid
/// energy ratio. With `near_mono_side_reduction` (FLAME), the
/// side share ramps to zero as the ratio falls from -30 dB to
/// -40 dB.
#[allow(clippy::manual_clamp)] // C form; clamp() would differ on NaN
pub fn reduce_side(
    targ_bits: &mut [i32; 2],
    ms_ener_ratio: FLOAT,
    mean_bits: i32,
    max_bits: i32,
    near_mono_side_reduction: i32,
) {
    /* 1 = regular stereo, 0 = side channel negligible */
    let mut t: FLOAT = 1.0;
    let mut side_floor = 125;

    debug_assert!(max_bits <= MAX_BITS_PER_GRANULE);
    debug_assert!(targ_bits[0] + targ_bits[1] <= MAX_BITS_PER_GRANULE);

    /*  ms_ener_ratio = 0:  allocate 66/33  mid/side  fac=.33
     *  ms_ener_ratio =.5:  allocate 50/50 mid/side   fac= 0 */
    /* 75/25 split is fac=.5 */
    /* C computes this in double (the literals are double) */
    let mut fac = (0.33 * (0.5 - ms_ener_ratio as f64) / 0.5) as FLOAT;
    if fac < 0.0 {
        fac = 0.0;
    }
    if fac > 0.5 {
        fac = 0.5;
    }

    if near_mono_side_reduction != 0 {
        /* Forecast: when side energy is < -30 dB of the total (e.g. mono
         * stretches of a podcast mixed in stereo, with independent dither per
         * channel), the stock 66/33 split and 125-bit side floor waste up to a
         * quarter of the bitrate on noise. Ramp (in log energy) from stock
         * behaviour at -30 dB to giving the side's entire share to mid at
         * -40 dB. Stereo inserts (music, effects) are typically > -20 dB and
         * get stock behaviour; this is evaluated per granule. */
        let lo: FLOAT = 1e-4;
        let hi: FLOAT = 1e-3;
        if ms_ener_ratio <= lo {
            t = 0.0;
        } else if ms_ener_ratio < hi {
            t = (((ms_ener_ratio / lo) as f64).ln() / ((hi / lo) as f64).ln()) as FLOAT;
        }
        fac = t * fac + (1.0 - t) * 1.0;
        side_floor = (t * 125.0) as i32;
    }

    /* number of bits to move from side channel to mid channel;
    C: fac * .5 * (sum) is double, truncated on assignment */
    let mut move_bits = (fac as f64 * 0.5 * (targ_bits[0] + targ_bits[1]) as f64) as i32;

    if move_bits > MAX_BITS_PER_CHANNEL - targ_bits[0] {
        move_bits = MAX_BITS_PER_CHANNEL - targ_bits[0];
    }
    if move_bits < 0 {
        move_bits = 0;
    }

    if targ_bits[1] >= side_floor {
        /* dont reduce side channel below 125 bits */
        if targ_bits[1] - move_bits > side_floor {
            /* if mid channel already has 2x more than average, dont bother */
            /* mean_bits = bits per granule (for both channels) */
            if targ_bits[0] < mean_bits {
                targ_bits[0] += move_bits;
            }
            targ_bits[1] -= move_bits;
        } else {
            targ_bits[0] += targ_bits[1] - side_floor;
            targ_bits[1] = side_floor;
        }
    }

    move_bits = targ_bits[0] + targ_bits[1];
    if move_bits > max_bits {
        targ_bits[0] = max_bits * targ_bits[0] / move_bits;
        targ_bits[1] = max_bits * targ_bits[1] / move_bits;
    }
    debug_assert!(targ_bits[0] <= MAX_BITS_PER_CHANNEL);
    debug_assert!(targ_bits[1] <= MAX_BITS_PER_CHANNEL);
    debug_assert!(targ_bits[0] + targ_bits[1] <= MAX_BITS_PER_GRANULE);
}

/// Port of `qp_fast_log2f()` (quantize_pvt.c, FLAME): approximate
/// log2 by exponent extraction plus an atanh series on the
/// mantissa. All arithmetic is `f32`, in C's order. Constants are
/// copied digit for digit from C, hence the precision allowance.
#[allow(clippy::excessive_precision)]
fn qp_fast_log2f(x: f32) -> f32 {
    let u = x.to_bits();
    let e = ((u >> 23) & 0xFF) as i32 - 127;
    let m = f32::from_bits((u & 0x007F_FFFF) | 0x3F80_0000);
    let r = (m - 1.0) / (m + 1.0);
    let r2 = r * r;
    let l2 = 2.8853900818 * r * (1.0 + r2 * (0.33333333 + r2 * (0.20000000 + r2 * 0.14285714)));
    e as f32 + l2
}

/// Port of `qp_fast_exp2f()` (quantize_pvt.c, FLAME): approximate
/// 2^x by a Taylor polynomial on the fraction times the exponent
/// bits. All arithmetic is `f32`, in C's order. Constants are
/// copied digit for digit from C (0.69314718 is FLAME's, not
/// LN_2), hence the allowances.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn qp_fast_exp2f(x: f32) -> f32 {
    if x < -126.0 {
        return 0.0;
    }
    let x = if x > 127.0 { 127.0 } else { x };
    let k = x.floor() as i32;
    let f = x - k as f32;
    let p = 1.0
        + f * (0.69314718
            + f * (0.24022651 + f * (0.05550411 + f * (0.00961813 + f * 0.00133336))));
    p * f32::from_bits(((k + 127) as u32) << 23)
}

/// Port of `athAdjust()` (quantize_pvt.c): lower the ATH value `x`
/// according to the loudness `a` — the part of `x` (in dB) above
/// `ath_floor` is scaled by a factor that shrinks for quieter
/// granules. (Robert Hegemann 2001-04-27; FLAME fast log2/exp2.)
#[allow(non_snake_case, clippy::excessive_precision)]
pub fn athAdjust(a: FLOAT, x: FLOAT, ath_floor: FLOAT, ATHfixpoint: f32) -> FLOAT {
    /*  work in progress */
    let o: FLOAT = 90.30873362;
    let p: FLOAT = if ATHfixpoint < 1.0 {
        94.82444863
    } else {
        ATHfixpoint
    };
    let mut u = qp_fast_log2f(x) * 3.0102999566;
    let v = a * a;
    let mut w = 0.0;
    u -= ath_floor; /* undo scaling */
    if v > 1e-20 {
        w = 1.0 + qp_fast_log2f(v) * (3.0102999566 / o);
    }
    if w < 0.0 {
        w = 0.0;
    }
    u *= w;
    u += ath_floor + o - p; /* redo scaling */

    qp_fast_exp2f(0.3321928095 * u)
}

/// Port of `find_max_nonzero_coeff()` (quantize_pvt.c): the highest
/// spectral line of a granule that needs coding — the highest line
/// above 1e-12, rounded up to an odd line in a long block or to
/// the end of its group of six in short blocks, capped below
/// 44 kHz without sfb21_extra.
fn find_max_nonzero_coeff(gfc: &LameInternalFlags, cod_info: &GrInfo) -> i32 {
    let cfg = &gfc.cfg;
    let xr = &cod_info.granule.xr;
    let mut max_nonzero = 0;
    let mut k = 575;
    while k > 0 {
        if xr[k as usize].abs() > 1e-12 {
            max_nonzero = k;
            break;
        }
        k -= 1;
    }
    if cod_info.granule.block_type != SHORT_TYPE {
        /* NORM, START or STOP type, but not SHORT */
        max_nonzero |= 1; /* only odd numbers */
    } else {
        max_nonzero /= 6; /* 3 short blocks */
        max_nonzero *= 6;
        max_nonzero += 5;
    }

    if gfc.sv_qnt.sfb21_extra == 0 && cfg.samplerate_out < 44000 {
        let sfb_l = if cfg.samplerate_out <= 8000 {
            SBPSY_l_8KHZ
        } else {
            SBPSY_l
        };
        let sfb_s = if cfg.samplerate_out <= 8000 {
            SBPSY_s_8KHZ
        } else {
            SBPSY_s
        };
        /* NORM, START or STOP type, but not SHORT */
        let limit = if cod_info.granule.block_type != SHORT_TYPE {
            gfc.scalefac_band.l[sfb_l] - 1
        } else {
            3 * gfc.scalefac_band.s[sfb_s] - 1
        };
        if max_nonzero > limit {
            max_nonzero = limit;
        }
    }
    max_nonzero
}

/// C `Max(xmin, DBL_EPSILON)` (quantize_pvt.c): the comparison is
/// in double, the result truncated to `FLOAT` on assignment.
fn max_dbl_epsilon(xmin: FLOAT) -> FLOAT {
    if xmin as f64 > f64::EPSILON {
        xmin
    } else {
        f64::EPSILON as FLOAT
    }
}

/// Port of `calc_xmin()` (quantize_pvt.c): allowed distortion per
/// scalefactor band, `xmin(sb) = ratio(sb) * en(sb) / bw(sb)`,
/// floored by the ATH (with the FLAME HF masking cap); writes
/// `psymax` entries to `pxmin` and returns the number of bands
/// with energy above ATH. C dereferences `gfc->ATH`/`gfc->cd_psy`
/// unconditionally; here a missing ATH returns 0 and a missing
/// psy-constant table skips the temporal masking step.
pub fn calc_xmin(
    gfc: &LameInternalFlags,
    ratio: &IiiPsyRatio,
    cod_info: &mut GrInfo,
    pxmin: &mut [FLOAT],
) -> i32 {
    let cfg = &gfc.cfg;
    let Some(ath) = gfc.ATH.as_deref() else {
        return 0;
    };
    let mut j = 0usize; /* running spectral line */
    let mut p = 0usize; /* running pxmin entry */
    let mut ath_over = 0;
    let mut gsfb = 0;

    while gsfb < cod_info.granule.psy_lmax {
        let mut xmin = athAdjust(
            ath.adjust_factor,
            ath.l[gsfb as usize],
            ath.floor,
            cfg.ATHfixpoint,
        );
        let ath_l = xmin;
        xmin *= gfc.sv_qnt.longfact[gsfb as usize];

        let width = cod_info.granule.width[gsfb as usize];
        let rh1 = xmin / width as FLOAT;
        let mut rh2 = f64::EPSILON as FLOAT; /* C: rh2 = DBL_EPSILON */
        let mut en0 = 0.0;
        let mut l = 0;
        while l < width {
            let xa = cod_info.granule.xr[j];
            j += 1;
            let x2 = xa * xa;
            en0 += x2;
            rh2 += if x2 < rh1 { x2 } else { rh1 };
            l += 1;
        }
        if en0 > xmin {
            ath_over += 1;
        }

        let rh3 = if en0 < xmin {
            en0
        } else if rh2 < xmin {
            xmin
        } else {
            rh2
        };
        xmin = rh3;
        /* ATHonly keeps the ATH computed above and drops the masking the
        psychoacoustic model derived from the signal, which is what the
        setting asks for. */
        if cfg.ATHonly == 0 {
            let e = ratio.en.l[gsfb as usize];
            if e > 1e-12 {
                let mut x = en0 * ratio.thm.l[gsfb as usize] / e;
                x *= gfc.sv_qnt.longfact[gsfb as usize];
                if xmin < x {
                    xmin = x;
                }
            }
        }
        if cfg.hf_masking_cap > 0.0
            && en0 > ath_l
            && gfc.scalefac_band.l[gsfb as usize] as FLOAT
                * cfg.samplerate_out as FLOAT
                * (1.0 / 1152.0)
                >= cfg.hf_masking_cap_freq
        {
            /* Forecast: don't let audible HF bands be quantized away entirely */
            let cap = en0 * cfg.hf_masking_cap;
            if xmin > cap {
                xmin = cap;
            }
        }
        xmin = max_dbl_epsilon(xmin);
        cod_info.granule.energy_above_cutoff[gsfb as usize] =
            if en0 > xmin + 1e-14 { 1 } else { 0 };
        pxmin[p] = xmin;
        p += 1;
        gsfb += 1;
    } /* end of long block loop */

    cod_info.granule.max_nonzero_coeff = find_max_nonzero_coeff(gfc, cod_info);

    let mut sfb = cod_info.granule.sfb_smin;
    while gsfb < cod_info.granule.psymax {
        let tmp_ath_raw = athAdjust(
            ath.adjust_factor,
            ath.s[sfb as usize],
            ath.floor,
            cfg.ATHfixpoint,
        );
        let tmp_ath = tmp_ath_raw * gfc.sv_qnt.shortfact[sfb as usize];

        let width = cod_info.granule.width[gsfb as usize];
        let mut b = 0;
        while b < 3 {
            let mut en0 = 0.0;
            let rh1 = tmp_ath / width as FLOAT;
            let mut rh2 = f64::EPSILON as FLOAT;
            let mut l = 0;
            while l < width {
                let xa = cod_info.granule.xr[j];
                j += 1;
                let x2 = xa * xa;
                en0 += x2;
                rh2 += if x2 < rh1 { x2 } else { rh1 };
                l += 1;
            }
            if en0 > tmp_ath {
                ath_over += 1;
            }

            let rh3 = if en0 < tmp_ath {
                en0
            } else if rh2 < tmp_ath {
                tmp_ath
            } else {
                rh2
            };
            let mut xmin = rh3;
            /* As above, and ATHshort asks for it on short blocks only. */
            if cfg.ATHonly == 0 && cfg.ATHshort == 0 {
                let e = ratio.en.s[sfb as usize][b as usize];
                if e > 1e-12 {
                    let mut x = en0 * ratio.thm.s[sfb as usize][b as usize] / e;
                    x *= gfc.sv_qnt.shortfact[sfb as usize];
                    if xmin < x {
                        xmin = x;
                    }
                }
            }
            if cfg.hf_masking_cap > 0.0
                && en0 > tmp_ath_raw
                && gfc.scalefac_band.s[sfb as usize] as FLOAT
                    * cfg.samplerate_out as FLOAT
                    * (1.0 / 384.0)
                    >= cfg.hf_masking_cap_freq
            {
                let cap = en0 * cfg.hf_masking_cap;
                if xmin > cap {
                    xmin = cap;
                }
            }
            xmin = max_dbl_epsilon(xmin);
            cod_info.granule.energy_above_cutoff[(gsfb + b) as usize] =
                if en0 > xmin + 1e-14 { 1 } else { 0 };
            pxmin[p] = xmin;
            p += 1;
            b += 1;
        } /* b */
        if cfg.use_temporal_masking_effect != 0 {
            if let Some(cd_psy) = gfc.cd_psy.as_deref() {
                /* C: pxmin[-3], pxmin[-2], pxmin[-1] */
                if pxmin[p - 3] > pxmin[p - 2] {
                    pxmin[p - 2] += (pxmin[p - 3] - pxmin[p - 2]) * cd_psy.decay;
                }
                if pxmin[p - 2] > pxmin[p - 1] {
                    pxmin[p - 1] += (pxmin[p - 2] - pxmin[p - 1]) * cd_psy.decay;
                }
            }
        }
        sfb += 1;
        gsfb += 3;
    } /* end of short block sfb loop */

    ath_over
}

/// Port of `calc_noise_core_c()` (quantize_pvt.c): quantization
/// noise energy of `l` line pairs starting at `*startline`, which
/// is advanced past them. Lines above count1 contribute their full
/// energy, count1 lines the error against 0/`step`, big-values
/// lines the error against `pow43[ix] * step`.
fn calc_noise_core_c(cod_info: &GrInfo, startline: &mut i32, l: i32, step: FLOAT) -> FLOAT {
    let mut noise = 0.0;
    let mut j = *startline;
    let ix = &cod_info.quant.l3_enc;
    let xr = &cod_info.granule.xr;

    let mut l = l;
    if j > cod_info.huffman.count1 {
        while l > 0 {
            l -= 1;
            let mut temp = xr[j as usize];
            j += 1;
            noise += temp * temp;
            temp = xr[j as usize];
            j += 1;
            noise += temp * temp;
        }
    } else if j > cod_info.huffman.big_values {
        let ix01 = [0.0, step];
        while l > 0 {
            l -= 1;
            let mut temp = xr[j as usize].abs() - ix01[ix[j as usize] as usize];
            j += 1;
            noise += temp * temp;
            temp = xr[j as usize].abs() - ix01[ix[j as usize] as usize];
            j += 1;
            noise += temp * temp;
        }
    } else {
        while l > 0 {
            l -= 1;
            let mut temp = xr[j as usize].abs() - pow43[ix[j as usize] as usize] * step;
            j += 1;
            noise += temp * temp;
            temp = xr[j as usize].abs() - pow43[ix[j as usize] as usize] * step;
            j += 1;
            noise += temp * temp;
        }
    }

    *startline = j;
    noise
}

/// Port of `calc_noise()` (quantize_pvt.c): per-band quantization
/// noise relative to masking (`l3_xmin`), summed in dB into `res`;
/// `distort` receives the per-band noise/masking ratio. Bands
/// whose step matches `prev_noise` reuse its cached values.
/// Returns the number of bands over masking.
///
/// dB scale of the per-band log values: -oo dB => -1.00,
/// -6 dB => -0.97, -3 dB => -0.80, -1 dB => -0.38, 0 dB => 0.00,
/// +1 dB => +0.49, +3 dB => +1.68, +6 dB => +3.69,
/// +10 dB => +6.45.
pub fn calc_noise(
    cod_info: &GrInfo,
    l3_xmin: &[FLOAT],
    distort: &mut [FLOAT],
    res: &mut CalcNoiseResult,
    mut prev_noise: Option<&mut CalcNoiseData>,
) -> i32 {
    let mut over = 0;
    let mut over_noise_db = 0.0;
    let mut tot_noise_db = 0.0; /* 0 dB relative to masking */
    let mut max_noise = -20.0; /* -200 dB relative to masking */
    let mut j = 0;

    res.over_SSD = 0;

    let mut sfb = 0;
    while sfb < cod_info.granule.psymax {
        let s = sfb_quant_step(cod_info, sfb);
        let r_l3_xmin = 1.0 / l3_xmin[sfb as usize];
        let distort_;
        let mut noise;

        let cached = match &prev_noise {
            Some(prev) if prev.step[sfb as usize] == s => {
                Some((prev.noise[sfb as usize], prev.noise_log[sfb as usize]))
            }
            _ => None,
        };
        if let Some((prev_noise_val, prev_noise_log)) = cached {
            /* use previously computed values */
            j += cod_info.granule.width[sfb as usize];
            distort_ = r_l3_xmin * prev_noise_val;
            noise = prev_noise_log;
        } else {
            let step = POW20(s);
            let mut l = cod_info.granule.width[sfb as usize] >> 1;

            if j + cod_info.granule.width[sfb as usize] > cod_info.granule.max_nonzero_coeff {
                let usefullsize = cod_info.granule.max_nonzero_coeff - j + 1;
                if usefullsize > 0 {
                    l = usefullsize >> 1;
                } else {
                    l = 0;
                }
            }

            noise = calc_noise_core_c(cod_info, &mut j, l, step);

            if let Some(prev) = &mut prev_noise {
                /* save noise values */
                prev.step[sfb as usize] = s;
                prev.noise[sfb as usize] = noise;
            }

            distort_ = r_l3_xmin * noise;

            /* multiplying here is adding in dB, but can overflow;
            FAST_LOG10 is double, truncated to FLOAT on store */
            noise = fast_log10(Max(distort_, 1e-20)) as FLOAT;

            if let Some(prev) = &mut prev_noise {
                /* save noise values */
                prev.noise_log[sfb as usize] = noise;
            }
        }
        distort[sfb as usize] = distort_;

        tot_noise_db += noise;

        if noise > 0.0 {
            /* C: Max((int) (noise * 10 + .5), 1); the + .5 is double */
            let tmp = Max(((noise * 10.0) as f64 + 0.5) as i32, 1);
            res.over_SSD += tmp * tmp;

            over += 1;
            over_noise_db += noise;
        }
        max_noise = Max(max_noise, noise);

        sfb += 1;
    }
    if let Some(prev) = &mut prev_noise {
        prev.global_gain = cod_info.quant.global_gain;
    }

    res.over_count = over;
    res.tot_noise = tot_noise_db;
    res.over_noise = over_noise_db;
    res.max_noise = max_noise;

    over
}

/// Port of `set_frame_pinfo()` (quantize_pvt.c): updates plotting
/// data for a whole frame. The frame analyzer is out of scope
/// (PORTING.md) and `PlottingData` is an opaque stub, so this is
/// a no-op; see the module docs for why encode output is
/// unaffected.
pub fn set_frame_pinfo(_gfc: &mut LameInternalFlags, _ratio: &[[IiiPsyRatio; 2]; 2]) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel_err(got: f64, want: f64) -> f64 {
        ((got - want) / want).abs()
    }

    #[test]
    fn pow_tables_match_powf() {
        // POW20/IPOW20 against the defining powers of two.
        assert_eq!(POW20(GLOBAL_GAIN_UNITY), 1.0);
        assert_eq!(IPOW20(GLOBAL_GAIN_UNITY), 1.0);
        for x in [-116, -64, -1, 0, 100, 210, 255] {
            let want = 2.0f64.powf((x - GLOBAL_GAIN_UNITY) as f64 * 0.25);
            assert!(rel_err(POW20(x) as f64, want) < 1e-6, "POW20({x})");
        }
        for x in [0, 100, 210, 255] {
            let want = 2.0f64.powf((x - GLOBAL_GAIN_UNITY) as f64 * -0.1875);
            assert!(rel_err(IPOW20(x) as f64, want) < 1e-6, "IPOW20({x})");
        }
        // pow43/adj43 spot values.
        assert_eq!(pow43[0], 0.0);
        assert!(rel_err(pow43[8] as f64, 16.0) < 1e-6);
        assert!(rel_err(pow43[27] as f64, 81.0) < 1e-6);
        assert_eq!(adj43[PRECALC_SIZE - 1], 0.5);
        let want_adj0 = 1.0 - 0.5f64.powf(0.75);
        assert!(rel_err(adj43[0] as f64, want_adj0) < 1e-6);
        // adj43 is the rounding offset: within (0, 1) everywhere.
        assert!(adj43.iter().all(|&a| a > 0.0 && a < 1.0));
    }

    #[test]
    fn static_tables_spot_values() {
        assert_eq!(pretab[10], 0);
        assert_eq!(pretab[11], 1);
        assert_eq!(pretab[17], 3);
        assert_eq!(pretab[21], 0);
        assert_eq!(nr_of_sfb_block[0][0], [6, 5, 5, 5]);
        assert_eq!(nr_of_sfb_block[5][2], [6, 18, 9, 0]);
        // 44.1 kHz row.
        assert_eq!(sfBandIndex[3].l[0], 0);
        assert_eq!(sfBandIndex[3].l[SBMAX_l], 576);
        assert_eq!(sfBandIndex[3].s[SBMAX_s], 192);
        // 48 kHz row.
        assert_eq!(sfBandIndex[4].l[SBMAX_l], 576);
        assert_eq!(sfBandIndex[4].l[21], 384);
    }

    #[test]
    fn sfb_quant_step_known_values() {
        let mut gi = GrInfo::default();
        gi.quant.global_gain = 210;
        assert_eq!(sfb_quant_step(&gi, 0), 210);
        gi.quant.scalefac[17] = 5;
        assert_eq!(sfb_quant_step(&gi, 17), 210 - 5 * 2);
        gi.quant.preflag = 1;
        assert_eq!(sfb_quant_step(&gi, 17), 210 - (5 + 3) * 2);
        gi.quant.scalefac_scale = 1;
        assert_eq!(sfb_quant_step(&gi, 17), 210 - (5 + 3) * 4);
        gi.granule.window[17] = 2;
        gi.quant.subblock_gain[2] = 3;
        assert_eq!(sfb_quant_step(&gi, 17), 210 - (5 + 3) * 4 - 24);
    }

    #[test]
    fn bits_in_range_edges() {
        assert_eq!(bits_in_range(10.9, 0, 100), 10);
        assert_eq!(bits_in_range(100.0, 0, 100), 100);
        assert_eq!(bits_in_range(1e30, 0, 100), 100);
        assert_eq!(bits_in_range(-5.0, 0, 100), 0);
        assert_eq!(bits_in_range(0.0, 0, 100), 0);
        assert_eq!(bits_in_range(0.5, 0, 100), 0);
    }

    #[test]
    fn reduce_side_stock_and_near_mono() {
        // Stock: ratio 0.5 (equal energy) moves nothing.
        let mut targ = [1000, 1000];
        reduce_side(&mut targ, 0.5, 2000, 2000, 0);
        assert_eq!(targ, [1000, 1000]);
        // Stock: ratio 0, fac = 0.33, move 0.33*0.5*2000 = 330.
        let mut targ = [1000, 1000];
        reduce_side(&mut targ, 0.0, 2000, 2000, 0);
        assert_eq!(targ, [1330, 670]);
        // Side floor: side keeps 125 bits.
        let mut targ = [1900, 200];
        reduce_side(&mut targ, 0.0, 3000, 2100, 0);
        assert_eq!(targ, [1975, 125]);
        // Near-mono: ratio below -40 dB gives the side share to mid
        // and drops the floor to 0.
        let mut targ = [1000, 1000];
        reduce_side(&mut targ, 1e-5, 2000, 2000, 1);
        assert_eq!(targ, [2000, 0]);
        // Near-mono at the -30 dB boundary: stock behaviour for
        // that ratio (fac = 0.33 * (0.5 - 0.001) / 0.5, move 329).
        let mut targ = [1000, 1000];
        reduce_side(&mut targ, 1e-3, 2000, 2000, 1);
        assert_eq!(targ, [1329, 671]);
    }

    #[test]
    fn ath_adjust_behaviour() {
        // Quiet granule (a ~ 0): w = 0, result is the floor term.
        let quiet = athAdjust(0.0, 1e-6, -10.0, 0.0);
        assert!(quiet > 0.0 && quiet.is_finite());
        // Louder granule masks more: ATH is lowered further.
        let loud = athAdjust(1.0, 1e-6, -10.0, 0.0);
        assert!(loud > 0.0 && loud < quiet);
        // Fast log2/exp2 round trip sanity.
        assert!((qp_fast_log2f(8.0) - 3.0).abs() < 1e-4);
        assert!((qp_fast_exp2f(3.0) - 8.0).abs() < 1e-3);
        assert_eq!(qp_fast_exp2f(-200.0), 0.0);
    }

    fn noise_granule() -> GrInfo {
        let mut gi = GrInfo::default();
        gi.granule.psymax = 1;
        gi.granule.width[0] = 4;
        gi.granule.max_nonzero_coeff = 575;
        gi.granule.xr[0] = 0.5;
        gi.granule.xr[1] = -0.5;
        gi.granule.xr[2] = 0.25;
        gi.granule.xr[3] = 0.0;
        gi.quant.global_gain = GLOBAL_GAIN_UNITY; // step = POW20(210) = 1
        gi
    }

    #[test]
    fn calc_noise_known_input() {
        // ix all zero: noise = 0.5^2 + 0.5^2 + 0.25^2 + 0 = 0.5625.
        let gi = noise_granule();
        let mut distort = [0.0; SFBMAX];
        let mut res = CalcNoiseResult::default();
        let over = calc_noise(&gi, &[0.5625], &mut distort, &mut res, None);
        assert_eq!(over, 0);
        assert_eq!(distort[0], 1.0);
        assert_eq!(res.over_count, 0);
        assert!(res.tot_noise.abs() < 1e-6);
        assert_eq!(res.over_SSD, 0);

        // Masking 10x lower: distort = 10, log10 = 1 dB over.
        let over = calc_noise(&gi, &[0.05625], &mut distort, &mut res, None);
        assert_eq!(over, 1);
        assert_eq!(distort[0], 10.0);
        assert!((res.tot_noise - 1.0).abs() < 1e-5);
        assert!((res.max_noise - 1.0).abs() < 1e-5);
        assert_eq!(res.over_SSD, 100); // tmp = 10, squared
    }

    #[test]
    fn calc_noise_prev_cache_reuse() {
        let gi = noise_granule();
        let mut distort = [0.0; SFBMAX];
        let mut res = CalcNoiseResult::default();
        let mut prev = CalcNoiseData::default();
        prev.step[0] = i32::MIN; // force a miss first
        calc_noise(&gi, &[0.5625], &mut distort, &mut res, Some(&mut prev));
        assert_eq!(prev.step[0], GLOBAL_GAIN_UNITY);
        assert_eq!(prev.noise[0], 0.5625);
        assert_eq!(prev.global_gain, GLOBAL_GAIN_UNITY);
        // Second call hits the cache and gives the same result.
        let mut res2 = CalcNoiseResult::default();
        let over = calc_noise(&gi, &[0.5625], &mut distort, &mut res2, Some(&mut prev));
        assert_eq!(over, 0);
        assert_eq!(distort[0], 1.0);
    }

    #[test]
    fn calc_xmin_smoke() {
        let mut gfc = LameInternalFlags::default();
        gfc.cfg.samplerate_out = 44100;
        gfc.scalefac_band = sfBandIndex[3];
        let ath = Ath {
            adjust_factor: 1.0,
            l: [1e-10; SBMAX_l],
            ..Ath::default()
        };
        gfc.ATH = Some(Box::new(ath));
        gfc.sv_qnt.longfact = [1.0; SBMAX_l];

        let mut gi = GrInfo::default();
        gi.granule.psy_lmax = 2;
        gi.granule.psymax = 2;
        gi.granule.width[0] = 4;
        gi.granule.width[1] = 4;
        for x in gi.granule.xr.iter_mut().take(8) {
            *x = 10.0;
        }
        let ratio = IiiPsyRatio::default(); // en = 0: ATH-only path
        let mut pxmin = [0.0; SFBMAX];
        let ath_over = calc_xmin(&gfc, &ratio, &mut gi, &mut pxmin);
        assert_eq!(ath_over, 2); // band energy 400 >> ATH
        assert!(pxmin[0] > 0.0 && pxmin[1] > 0.0);
        assert_eq!(gi.granule.max_nonzero_coeff, 7); // odd-rounded
        assert_eq!(gi.granule.energy_above_cutoff[0], 1);
    }

    #[test]
    fn iteration_init_factors() {
        let mut gfc = LameInternalFlags::default();
        gfc.cfg.samplerate_out = 44100;
        gfc.scalefac_band = sfBandIndex[3];
        gfc.ATH = Some(Box::new(Ath::default()));
        iteration_init(&mut gfc);
        assert_eq!(gfc.iteration_init_init, 1);
        // payload_long[1] = [-0.5, -0.25, -0.025, +0.5] dB, adjust 0.
        assert!(rel_err(gfc.sv_qnt.longfact[0] as f64, 10f64.powf(-0.05)) < 1e-6);
        assert!(rel_err(gfc.sv_qnt.longfact[21] as f64, 10f64.powf(0.05)) < 1e-6);
        assert!(rel_err(gfc.sv_qnt.shortfact[0] as f64, 10f64.powf(-0.2)) < 1e-6);
        // Second call is a no-op.
        gfc.sv_qnt.longfact[0] = 42.0;
        iteration_init(&mut gfc);
        assert_eq!(gfc.sv_qnt.longfact[0], 42.0);
    }
}
