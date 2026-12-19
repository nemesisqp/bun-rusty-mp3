//! Port of `libmp3lame/quantize.c` (+ declarations in
//! `quantize.h`): the stock iteration loops — `init_xrpow`,
//! `init_outer_loop`, `bin_search_StepSize`, `outer_loop` and its
//! noise-shaping helpers — and `CBR_iteration_loop`, which routes
//! to FLAME (`flame_quant::entry::flame_cbr_frame`, the port of
//! `flame_quant.h`, `#include`d at quantize.c:2043) when FLAME is
//! enabled for a two-granule frame.
//! Copyright (c) 1999-2000 Mark Taylor, (c) 1999-2003 Takehiro
//! Tominaga, (c) 2000-2019 Robert Hegemann, (c) 2001-2005 Gabriel
//! Bouvigne; FLAME modifications 2026-12-04/05/11 (CBR routing to
//! `flame_cbr_frame`, `cbr_keep_bit_budget`,
//! `near_mono_side_reduction` passed to `reduce_side`).
//! LGPL-2.0-or-later, same as the C source.
//!
//! Deviations, values unchanged:
//! - The VBR/ABR iteration loops are typed-error stubs
//!   ([`QuantizeError::VbrNotPorted`]): PORTING.md excludes the
//!   VBR quantizer (`vbrquantize.c`); FLAME is CBR-only and the
//!   host library keeps using rusty_mp3 outside the FLAME range.
//!   The VBR/ABR-only static helpers (`VBR_encode_granule`,
//!   `get_framebits`, `scale_max_bits`, `VBR_old_prepare`,
//!   `bitpressure_strategy`, `VBR_new_prepare`,
//!   `calc_target_bits`) are therefore not ported at all.
//! - `init_xrpow_core_neon`/`init_xrpow_core_sse` (SIMD) are not
//!   ported; `init_xrpow_core_init` always installs the scalar
//!   `init_xrpow_core_c`. The NEON variant sums in a different
//!   order, so this also fixes the summation order to the scalar
//!   one.
//! - C `static` helpers that `flame_quant.h` calls through the
//!   `#include` (`ms_convert`, `set_masking_lower`,
//!   `init_outer_loop`, `init_xrpow`) are `pub(crate)` here, as is
//!   `iteration_finish_one`.
//! - `CBR_iteration_loop` copies the granule's `GrInfo` (which is
//!   `Copy`) out of `gfc.l3_side`, quantizes the copy while
//!   holding `&mut gfc`, and writes it back before
//!   `iteration_finish_one`. Nothing on that path reads
//!   `gfc.l3_side.tt[gr][ch]` behind the copy's back (the callees
//!   read `cfg`/`scalefac_band`/`sv_qnt` and the `cod_info`
//!   argument), so the result is identical to C's pointer.
//! - `qsort` + `floatcompare` becomes `sort_by` with the same
//!   comparator; the sort is stable where C's is not, but equal
//!   elements are equal values, so the sorted array is identical.
//! - C `assert` becomes `debug_assert!`; `float`/`double`
//!   promotion follows C exactly (`sqrt`/`pow`/`fabs` are the
//!   double libm functions in C, so they are `f64` here and
//!   truncate on assignment to `FLOAT`).

#![allow(non_snake_case)]

use std::cmp::Ordering;

use crate::api::VbrMode;
use crate::quantize_pvt::{
    athAdjust, calc_noise, calc_xmin, nr_of_sfb_block, on_pe, pretab, reduce_side, IPOW20,
};
use crate::reservoir::{ResvAdjust, ResvFrameBegin, ResvFrameEnd};
use crate::takehiro::{
    best_huffman_divide, best_scalefac_store, count_bits, noquant_count_bits, scale_bitcount,
};
use crate::types::*;
use crate::util::fast_log10;

/// Error returned by the unported VBR/ABR iteration loops; see the
/// module docs. C has no such error (the loops return `void`);
/// this is the typed refusal PORTING.md requires outside the
/// FLAME-active CBR range instead of silently mis-encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizeError {
    /// `VBR_old_iteration_loop` / `VBR_new_iteration_loop` /
    /// `ABR_iteration_loop` (quantize.c) are not ported: the VBR
    /// quantizer is excluded from this crate.
    VbrNotPorted,
}

impl std::fmt::Display for QuantizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuantizeError::VbrNotPorted => {
                write!(f, "VBR/ABR iteration loop is not ported (CBR-only crate)")
            }
        }
    }
}

impl std::error::Error for QuantizeError {}

/// Port of `ms_convert()` (quantize.c:58): convert granule `gr`
/// between L/R and Mid/Side in place. `pub(crate)` because
/// `flame_quant.h` calls it through the `#include`.
pub(crate) fn ms_convert(l3_side: &mut IiiSideInfo, gr: i32) {
    let gr = gr as usize;
    let left = l3_side.tt[gr][0].granule.xr;
    let right = l3_side.tt[gr][1].granule.xr;
    // C: (FLOAT) (SQRT2 * 0.5), computed in double, cast to FLOAT.
    let scale = (SQRT2 * 0.5) as FLOAT;
    for i in 0..SAMPLES_PER_GRANULE {
        let l = left[i];
        let r = right[i];
        l3_side.tt[gr][0].granule.xr[i] = (l + r) * scale;
        l3_side.tt[gr][1].granule.xr[i] = (l - r) * scale;
    }
}

/// Port of `init_xrpow_core_c()` (quantize.c:83): fill
/// `xrpow[0..=upper]` with `|xr|^(3/4)`, sum `|xr|` into `sum`,
/// and track the largest `xrpow` in `cod_info.quant.xrpow_max`.
/// Signature matches [`InitXrpowCoreFn`] (util.h). The NEON/SSE
/// variants are not ported (see module docs).
pub fn init_xrpow_core_c(
    cod_info: &mut GrInfo,
    xrpow: &mut [FLOAT; SAMPLES_PER_GRANULE],
    upper: i32,
    sum: &mut FLOAT,
) {
    *sum = 0.0;
    let mut i = 0;
    while i <= upper {
        // C: tmp = fabs(xr[i]) — double fabs of a FLOAT, stored
        // back to FLOAT; exact, so f32 abs is identical. sqrt()
        // is the double libm function; the result truncates to
        // FLOAT on assignment.
        let tmp = cod_info.granule.xr[i as usize].abs();
        *sum += tmp;
        xrpow[i as usize] = ((tmp as f64) * (tmp as f64).sqrt()).sqrt() as FLOAT;
        if xrpow[i as usize] > cod_info.quant.xrpow_max {
            cod_info.quant.xrpow_max = xrpow[i as usize];
        }
        i += 1;
    }
}

/// Port of `init_xrpow_core_init()` (quantize.c:135): install the
/// `init_xrpow_core` routine. C picks NEON/SSE where available;
/// only the scalar routine is ported, so it is always installed.
pub fn init_xrpow_core_init(gfc: &mut LameInternalFlags) {
    gfc.init_xrpow_core = Some(init_xrpow_core_c);
}

/// Port of `init_xrpow()` (quantize.c:152): zero `xrpow` above
/// the highest nonzero coefficient and fill the rest via
/// `gfc.init_xrpow_core`; returns 1 if there is energy to
/// quantize, else 0 (and zeroes `l3_enc`). `pub(crate)` because
/// `flame_quant.h` calls it through the `#include`.
pub(crate) fn init_xrpow(
    gfc: &mut LameInternalFlags,
    cod_info: &mut GrInfo,
    xrpow: &mut [FLOAT; SAMPLES_PER_GRANULE],
) -> i32 {
    let mut sum: FLOAT = 0.0;
    let upper = cod_info.granule.max_nonzero_coeff;

    cod_info.quant.xrpow_max = 0.0;

    /* check if there is some energy we have to quantize
     * and calculate xrpow matching our fresh scalefactors */
    debug_assert!((0..=575).contains(&upper));
    for x in &mut xrpow[upper as usize..] {
        *x = 0.0;
    }

    // C dereferences the function pointer unconditionally
    // (iteration_init installed it); fall back to the scalar
    // routine rather than panic if it was never installed.
    let core = gfc.init_xrpow_core.unwrap_or(init_xrpow_core_c);
    core(cod_info, xrpow, upper, &mut sum);

    /* return 1 if we have something to quantize, else 0 */
    if sum > 1e-20f32 {
        let mut j = 0;
        if gfc.sv_qnt.substep_shaping & SubstepShapingBits::SUBSTEP_HALF_STEP as i32 != 0 {
            j = 1;
        }
        let mut i = 0;
        while i < cod_info.granule.psymax {
            gfc.sv_qnt.pseudohalf[i as usize] = j;
            i += 1;
        }
        return 1;
    }

    cod_info.quant.l3_enc = [0; SAMPLES_PER_GRANULE];
    0
}

/// Port of `psfb21_analogsilence()` (quantize.c:201, Gabriel
/// Bouvigne 2003): analog silence detection in the partitioned
/// sfb21 (or sfb12 for short blocks) — from the top of the band
/// down, zero coefficients below ATH, stopping at the first
/// coefficient above it. C dereferences `gfc->ATH`
/// unconditionally; a missing ATH returns without changes, as in
/// `calc_xmin`.
fn psfb21_analogsilence(gfc: &LameInternalFlags, cod_info: &mut GrInfo) {
    let Some(ath) = gfc.ATH.as_deref() else {
        return;
    };

    /* NORM, START or STOP type, but not SHORT blocks */
    if cod_info.granule.block_type != SHORT_TYPE {
        let mut stop = 0;
        let mut gsfb = PSFB21 as i32 - 1;
        while gsfb >= 0 && stop == 0 {
            let start = gfc.scalefac_band.psfb21[gsfb as usize];
            let end = gfc.scalefac_band.psfb21[gsfb as usize + 1];
            let mut ath21 = athAdjust(ath.adjust_factor, ath.psfb21[gsfb as usize], ath.floor, 0.0);
            if gfc.sv_qnt.longfact[21] > 1e-12f32 {
                ath21 *= gfc.sv_qnt.longfact[21];
            }
            let mut j = end - 1;
            while j >= start {
                if cod_info.granule.xr[j as usize].abs() < ath21 {
                    cod_info.granule.xr[j as usize] = 0.0;
                } else {
                    stop = 1;
                    break;
                }
                j -= 1;
            }
            gsfb -= 1;
        }
    } else {
        /* note: short blocks coeffs are reordered */
        for block in 0..3 {
            let mut stop = 0;
            let mut gsfb = PSFB12 as i32 - 1;
            while gsfb >= 0 && stop == 0 {
                let start = gfc.scalefac_band.s[12] * 3
                    + (gfc.scalefac_band.s[13] - gfc.scalefac_band.s[12]) * block
                    + (gfc.scalefac_band.psfb12[gsfb as usize] - gfc.scalefac_band.psfb12[0]);
                let end = start
                    + (gfc.scalefac_band.psfb12[gsfb as usize + 1]
                        - gfc.scalefac_band.psfb12[gsfb as usize]);
                let mut ath12 =
                    athAdjust(ath.adjust_factor, ath.psfb12[gsfb as usize], ath.floor, 0.0);
                if gfc.sv_qnt.shortfact[12] > 1e-12f32 {
                    ath12 *= gfc.sv_qnt.shortfact[12];
                }
                let mut j = end - 1;
                while j >= start {
                    if cod_info.granule.xr[j as usize].abs() < ath12 {
                        cod_info.granule.xr[j as usize] = 0.0;
                    } else {
                        stop = 1;
                        break;
                    }
                    j -= 1;
                }
                gsfb -= 1;
            }
        }
    }
}

/// Port of `init_outer_loop()` (quantize.c:269): initialize a
/// fresh `cod_info` (scalefactors zeroed, band widths/windows set,
/// short blocks re-ordered). `pub(crate)` because
/// `flame_quant.h` calls it through the `#include`.
pub(crate) fn init_outer_loop(gfc: &LameInternalFlags, cod_info: &mut GrInfo) {
    let cfg = &gfc.cfg;
    /* initialize fresh cod_info */
    cod_info.huffman.part2_3_length = 0;
    cod_info.huffman.big_values = 0;
    cod_info.huffman.count1 = 0;
    cod_info.quant.global_gain = GLOBAL_GAIN_UNITY;
    cod_info.quant.scalefac_compress = 0;
    /* mixed_block_flag, block_type was set in psymodel.c */
    cod_info.huffman.table_select[0] = 0;
    cod_info.huffman.table_select[1] = 0;
    cod_info.huffman.table_select[2] = 0;
    cod_info.quant.subblock_gain[0] = 0;
    cod_info.quant.subblock_gain[1] = 0;
    cod_info.quant.subblock_gain[2] = 0;
    cod_info.quant.subblock_gain[3] = 0; /* this one is always 0 */
    cod_info.huffman.region0_count = 0;
    cod_info.huffman.region1_count = 0;
    cod_info.quant.preflag = 0;
    cod_info.quant.scalefac_scale = 0;
    cod_info.huffman.count1table_select = 0;
    cod_info.quant.part2_length = 0;
    if cfg.samplerate_out <= 8000 {
        cod_info.granule.sfb_lmax = SBPSY_l_8KHZ as i32;
        cod_info.granule.sfb_smin = SBPSY_s_8KHZ as i32;
        cod_info.granule.psy_lmax = SBPSY_l_8KHZ as i32;
    } else {
        cod_info.granule.sfb_lmax = SBPSY_l as i32;
        cod_info.granule.sfb_smin = SBPSY_s as i32;
        cod_info.granule.psy_lmax = if gfc.sv_qnt.sfb21_extra != 0 {
            SBMAX_l as i32
        } else {
            SBPSY_l as i32
        };
    }
    cod_info.granule.psymax = cod_info.granule.psy_lmax;
    cod_info.granule.sfbmax = cod_info.granule.sfb_lmax;
    cod_info.granule.sfbdivide = 11;
    for sfb in 0..SBMAX_l {
        cod_info.granule.width[sfb] = gfc.scalefac_band.l[sfb + 1] - gfc.scalefac_band.l[sfb];
        cod_info.granule.window[sfb] = 3; /* which is always 0. */
    }
    if cod_info.granule.block_type == SHORT_TYPE {
        cod_info.granule.sfb_smin = 0;
        cod_info.granule.sfb_lmax = 0;
        if cod_info.granule.mixed_block_flag != 0 {
            /*
             *  MPEG-1:      sfbs 0-7 long block, 3-12 short blocks
             *  MPEG-2(.5):  sfbs 0-5 long block, 3-12 short blocks
             */
            cod_info.granule.sfb_smin = 3;
            cod_info.granule.sfb_lmax = cfg.mode_gr * 2 + 4;
        }
        if cfg.samplerate_out <= 8000 {
            cod_info.granule.psymax =
                cod_info.granule.sfb_lmax + 3 * (SBPSY_s_8KHZ as i32 - cod_info.granule.sfb_smin);
            cod_info.granule.sfbmax =
                cod_info.granule.sfb_lmax + 3 * (SBPSY_s_8KHZ as i32 - cod_info.granule.sfb_smin);
        } else {
            cod_info.granule.psymax = cod_info.granule.sfb_lmax
                + 3 * ((if gfc.sv_qnt.sfb21_extra != 0 {
                    SBMAX_s as i32
                } else {
                    SBPSY_s as i32
                }) - cod_info.granule.sfb_smin);
            cod_info.granule.sfbmax =
                cod_info.granule.sfb_lmax + 3 * (SBPSY_s as i32 - cod_info.granule.sfb_smin);
        }
        cod_info.granule.sfbdivide = cod_info.granule.sfbmax - 18;
        cod_info.granule.psy_lmax = cod_info.granule.sfb_lmax;
        /* re-order the short blocks, for more efficient encoding
         * below. By Takehiro TOMINAGA: within each scalefactor
         * band, data is given for successive time windows,
         * beginning with window 0 and ending with window 2. */
        let ixwork = cod_info.granule.xr;
        let mut ix = gfc.scalefac_band.l[cod_info.granule.sfb_lmax as usize] as usize;
        let mut sfb = cod_info.granule.sfb_smin;
        while sfb < SBMAX_s as i32 {
            let start = gfc.scalefac_band.s[sfb as usize];
            let end = gfc.scalefac_band.s[sfb as usize + 1];
            for window in 0..3 {
                let mut l = start;
                while l < end {
                    cod_info.granule.xr[ix] = ixwork[(3 * l + window) as usize];
                    ix += 1;
                    l += 1;
                }
            }
            sfb += 1;
        }

        let mut j = cod_info.granule.sfb_lmax;
        let mut sfb = cod_info.granule.sfb_smin;
        while sfb < SBMAX_s as i32 {
            let width = gfc.scalefac_band.s[sfb as usize + 1] - gfc.scalefac_band.s[sfb as usize];
            cod_info.granule.width[j as usize] = width;
            cod_info.granule.width[j as usize + 1] = width;
            cod_info.granule.width[j as usize + 2] = width;
            cod_info.granule.window[j as usize] = 0;
            cod_info.granule.window[j as usize + 1] = 1;
            cod_info.granule.window[j as usize + 2] = 2;
            j += 3;
            sfb += 1;
        }
    }

    cod_info.huffman.count1bits = 0;
    cod_info.quant.sfb_partition_table = Some(&nr_of_sfb_block[0][0]);
    cod_info.quant.slen[0] = 0;
    cod_info.quant.slen[1] = 0;
    cod_info.quant.slen[2] = 0;
    cod_info.quant.slen[3] = 0;

    cod_info.granule.max_nonzero_coeff = 575;

    /* fresh scalefactors are all zero */
    cod_info.quant.scalefac = [0; SFBMAX];

    if cfg.vbr != VbrMode::vbr_mt
        && cfg.vbr != VbrMode::vbr_mtrh
        && cfg.vbr != VbrMode::vbr_abr
        && cfg.vbr != VbrMode::vbr_off
    {
        psfb21_analogsilence(gfc, cod_info);
    }
}

/// Port of `binsearchDirection_t` (quantize.c:407).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum BinsearchDirection {
    BINSEARCH_NONE,
    BINSEARCH_UP,
    BINSEARCH_DOWN,
}

/// Port of `bin_search_StepSize()` (quantize.c:413): binary step
/// size search used by `outer_loop` to get a quantizer step size
/// (global gain) to start with; returns the bit count at that
/// gain and remembers the gain/step for the next granule.
fn bin_search_StepSize(
    gfc: &mut LameInternalFlags,
    cod_info: &mut GrInfo,
    mut desired_rate: i32,
    ch: i32,
    xrpow: &[FLOAT],
) -> i32 {
    let mut n_bits: i32;
    let mut current_step = gfc.sv_qnt.CurrentStep[ch as usize];
    let mut flag_gone_over = 0;
    let start = gfc.sv_qnt.OldValue[ch as usize];
    let mut direction = BinsearchDirection::BINSEARCH_NONE;
    cod_info.quant.global_gain = start;
    desired_rate -= cod_info.quant.part2_length;

    debug_assert!(current_step != 0);
    // The C loop has no explicit bound; it terminates because a
    // direction change (or hitting the gain clamp) sets
    // flag_gone_over, after which every further step halves
    // current_step until the current_step == 1 break, and a
    // monotone run reaches the gain clamp the same way.
    loop {
        let step;
        n_bits = count_bits(gfc, xrpow, cod_info, None);

        if current_step == 1 || n_bits == desired_rate {
            break; /* nothing to adjust anymore */
        }

        if n_bits > desired_rate {
            /* increase Quantize_StepSize */
            if direction == BinsearchDirection::BINSEARCH_DOWN {
                flag_gone_over = 1;
            }
            if flag_gone_over != 0 {
                current_step /= 2;
            }
            direction = BinsearchDirection::BINSEARCH_UP;
            step = current_step;
        } else {
            /* decrease Quantize_StepSize */
            if direction == BinsearchDirection::BINSEARCH_UP {
                flag_gone_over = 1;
            }
            if flag_gone_over != 0 {
                current_step /= 2;
            }
            direction = BinsearchDirection::BINSEARCH_DOWN;
            step = -current_step;
        }
        cod_info.quant.global_gain += step;
        if cod_info.quant.global_gain < 0 {
            cod_info.quant.global_gain = 0;
            flag_gone_over = 1;
        }
        if cod_info.quant.global_gain > GLOBAL_GAIN_MAX {
            cod_info.quant.global_gain = GLOBAL_GAIN_MAX;
            flag_gone_over = 1;
        }
    }

    debug_assert!(cod_info.quant.global_gain >= 0);
    debug_assert!(cod_info.quant.global_gain <= GLOBAL_GAIN_MAX);

    while n_bits > desired_rate && cod_info.quant.global_gain < GLOBAL_GAIN_MAX {
        cod_info.quant.global_gain += 1;
        n_bits = count_bits(gfc, xrpow, cod_info, None);
    }
    gfc.sv_qnt.CurrentStep[ch as usize] = if start - cod_info.quant.global_gain >= 4 {
        4
    } else {
        2
    };
    gfc.sv_qnt.OldValue[ch as usize] = cod_info.quant.global_gain;
    cod_info.huffman.part2_3_length = n_bits;
    n_bits
}

/// Port of `floatcompare()` (quantize.c:489): `qsort` comparator
/// for `FLOAT`s. NaN compares equal to everything, as in C (both
/// `>` and `<` are false).
fn floatcompare(a: &FLOAT, b: &FLOAT) -> Ordering {
    if a > b {
        Ordering::Greater
    } else if a < b {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

/// Port of `trancate_smallspectrums()` (quantize.c:500, Takehiro
/// Tominaga 2002-07-21; spelling as in C): truncate smaller
/// numbers into 0 as long as the noise threshold is allowed.
/// `work` is scratch space of `SAMPLES_PER_GRANULE` floats (the
/// caller passes `xrpow`, which is dead by then).
fn trancate_smallspectrums(
    gfc: &LameInternalFlags,
    gi: &mut GrInfo,
    l3_xmin: &[FLOAT],
    work: &mut [FLOAT],
) {
    let mut distort = [0.0; SFBMAX];
    let mut dummy = CalcNoiseResult::default();

    if ((gfc.sv_qnt.substep_shaping & SubstepShapingBits::SUBSTEP_SHORT_BLOCKS as i32) == 0
        && gi.granule.block_type == SHORT_TYPE)
        || gfc.sv_qnt.substep_shaping & SubstepShapingBits::SUBSTEP_RESV_FULL as i32 != 0
    {
        return;
    }
    let _ = calc_noise(gi, l3_xmin, &mut distort[..], &mut dummy, None);
    for j in 0..SAMPLES_PER_GRANULE {
        let mut xr: FLOAT = 0.0;
        if gi.quant.l3_enc[j] != 0 {
            xr = gi.granule.xr[j].abs();
        }
        work[j] = xr;
    }

    // Faithful to C, including that j accumulates band widths
    // only from the starting band (8, or 6 for short blocks), so
    // the work/l3_enc offsets are relative to that band, not to
    // the granule start.
    let mut j = 0;
    let mut sfb = 8;
    if gi.granule.block_type == SHORT_TYPE {
        sfb = 6;
    }
    loop {
        let mut width = gi.granule.width[sfb as usize];
        j += width;
        if distort[sfb as usize] < 1.0f32 {
            work[(j - width) as usize..j as usize].sort_by(floatcompare);
            if !eq(work[(j - 1) as usize] as f64, 0.0) {
                /* not an all-zero sfb */
                // C: (1.0 - distort[sfb]) * l3_xmin[sfb] in double,
                // stored to FLOAT.
                let mut allowed_noise =
                    ((1.0 - distort[sfb as usize] as f64) * l3_xmin[sfb as usize] as f64) as FLOAT;
                let mut trancate_threshold: FLOAT = 0.0;
                let mut start = 0;
                loop {
                    let mut nsame = 1;
                    while start + nsame < width {
                        if neq(
                            work[(start + j - width) as usize] as f64,
                            work[(start + j + nsame - width) as usize] as f64,
                        ) {
                            break;
                        }
                        nsame += 1;
                    }

                    let noise = work[(start + j - width) as usize]
                        * work[(start + j - width) as usize]
                        * nsame as FLOAT;
                    if allowed_noise < noise {
                        if start != 0 {
                            trancate_threshold = work[(start + j - width - 1) as usize];
                        }
                        break;
                    }
                    allowed_noise -= noise;
                    start += nsame;
                    if start >= width {
                        break;
                    }
                }
                if !eq(trancate_threshold as f64, 0.0) {
                    loop {
                        if gi.granule.xr[(j - width) as usize].abs() <= trancate_threshold {
                            gi.quant.l3_enc[(j - width) as usize] = 0;
                        }
                        width -= 1;
                        if width <= 0 {
                            break;
                        }
                    }
                }
            }
        }
        sfb += 1;
        if sfb >= gi.granule.psymax {
            break;
        }
    }

    gi.huffman.part2_3_length = noquant_count_bits(gfc, gi, None);
}

/// Port of `loop_break()` (quantize.c:579): returns 0 if there is
/// a scalefactor which has not been amplified, else 1.
fn loop_break(cod_info: &GrInfo) -> i32 {
    let mut sfb = 0;
    while sfb < cod_info.granule.sfbmax {
        if cod_info.quant.scalefac[sfb as usize]
            + cod_info.quant.subblock_gain[cod_info.granule.window[sfb as usize] as usize]
            == 0
        {
            return 0;
        }
        sfb += 1;
    }
    1
}

/// Port of `penalties()` (quantize.c:607). The `FAST_LOG10`
/// macro feeds its argument to `fast_log2(FLOAT)`, so the double
/// expression truncates to `f32` first.
fn penalties(noise: f64) -> f64 {
    fast_log10((0.368 + 0.632 * noise * noise * noise) as f32)
}

/// Port of `get_klemm_noise()` (quantize.c:613).
fn get_klemm_noise(distort: &[FLOAT], gi: &GrInfo) -> f64 {
    let mut klemm_noise = 1e-37f64;
    let mut sfb = 0;
    while sfb < gi.granule.psymax {
        klemm_noise += penalties(distort[sfb as usize] as f64);
        sfb += 1;
    }
    Max(1e-20, klemm_noise)
}

/// Port of `quant_compare()` (quantize.c:624): several different
/// codes (`quant_comp`) to decide which quantization is better;
/// returns 1 if `calc` beats `best`. Case 8 first overwrites
/// `calc.max_noise` with the Klemm noise. Noise is in dB
/// relative to the masking thresholds.
fn quant_compare(
    quant_comp: i32,
    best: &CalcNoiseResult,
    calc: &mut CalcNoiseResult,
    gi: &GrInfo,
    distort: &[FLOAT],
) -> i32 {
    let mut better: bool;

    match quant_comp {
        0 => {
            better = calc.over_count < best.over_count
                || (calc.over_count == best.over_count && calc.over_noise < best.over_noise)
                || (calc.over_count == best.over_count
                    && eq(calc.over_noise as f64, best.over_noise as f64)
                    && calc.tot_noise < best.tot_noise);
        }
        8 => {
            // C: calc->max_noise = get_klemm_noise(...) (double
            // truncated to FLOAT), then falls through to case 1.
            calc.max_noise = get_klemm_noise(distort, gi) as FLOAT;
            better = calc.max_noise < best.max_noise;
        }
        1 => {
            better = calc.max_noise < best.max_noise;
        }
        2 => {
            better = calc.tot_noise < best.tot_noise;
        }
        3 => {
            better = calc.tot_noise < best.tot_noise && calc.max_noise < best.max_noise;
        }
        4 => {
            // The 0.2/0.05/0.1/0.15 literals are double in C, so
            // those comparisons promote to f64; the tot_noise sums
            // stay FLOAT.
            better = (calc.max_noise <= 0.0f32 && best.max_noise as f64 > 0.2)
                || (calc.max_noise <= 0.0f32
                    && best.max_noise < 0.0f32
                    && best.max_noise as f64 > calc.max_noise as f64 - 0.2
                    && calc.tot_noise < best.tot_noise)
                || (calc.max_noise <= 0.0f32
                    && best.max_noise > 0.0f32
                    && best.max_noise as f64 > calc.max_noise as f64 - 0.2
                    && calc.tot_noise < best.tot_noise + best.over_noise)
                || (calc.max_noise > 0.0f32
                    && best.max_noise as f64 > -0.05
                    && best.max_noise as f64 > calc.max_noise as f64 - 0.1
                    && calc.tot_noise + calc.over_noise < best.tot_noise + best.over_noise)
                || (calc.max_noise > 0.0f32
                    && best.max_noise as f64 > -0.1
                    && best.max_noise as f64 > calc.max_noise as f64 - 0.15
                    && calc.tot_noise + calc.over_noise + calc.over_noise
                        < best.tot_noise + best.over_noise + best.over_noise);
        }
        5 => {
            better = calc.over_noise < best.over_noise
                || (eq(calc.over_noise as f64, best.over_noise as f64)
                    && calc.tot_noise < best.tot_noise);
        }
        6 => {
            better = calc.over_noise < best.over_noise
                || (eq(calc.over_noise as f64, best.over_noise as f64)
                    && (calc.max_noise < best.max_noise
                        || (eq(calc.max_noise as f64, best.max_noise as f64)
                            && calc.tot_noise <= best.tot_noise)));
        }
        7 => {
            better = calc.over_count < best.over_count || calc.over_noise < best.over_noise;
        }
        _ => {
            // C default and case 9.
            if best.over_count > 0 {
                /* there are distorted sfb */
                better = calc.over_SSD <= best.over_SSD;
                if calc.over_SSD == best.over_SSD {
                    better = calc.bits < best.bits;
                }
            } else {
                /* no distorted sfb */
                better = calc.max_noise < 0.0f32
                    && (calc.max_noise * 10.0f32 + calc.bits as FLOAT)
                        <= (best.max_noise * 10.0f32 + best.bits as FLOAT);
            }
        }
    }

    if best.over_count == 0 {
        /*
          If no distorted bands, only use this quantization
          if it is better, and if it uses less bits.
          Unfortunately, part2_3_length is sometimes a poor
          estimator of the final size at low bitrates.
        */
        better = better && calc.bits < best.bits;
    }

    better as i32
}

/// Port of `IFQSTEP34_FINE` (quantize.c:739): 2^(3/8), the factor
/// `xrpow` grows by for one scalefactor step when steps are
/// 1.5 dB. A double literal in C; truncated to `FLOAT` at use.
#[allow(clippy::excessive_precision)] // digits copied from C
const IFQSTEP34_FINE: f64 = 1.29683955465100964055;
/// Port of `IFQSTEP34_COARSE` (quantize.c:741): 2^(3/4), the same
/// when steps are 3 dB (`scalefac_scale` set).
#[allow(clippy::excessive_precision)] // digits copied from C
const IFQSTEP34_COARSE: f64 = 1.68179283050742922612;

/// Port of `amp_band()` (quantize.c:743): amplify the `xrpow`
/// values of one band by `amp`, keeping the granule maximum in
/// `xrpow_max` up to date. The C width argument is the slice
/// length.
fn amp_band(xr: &mut [FLOAT], amp: FLOAT, xrpow_max: &mut FLOAT) {
    for v in xr.iter_mut() {
        *v *= amp;
        if *v > *xrpow_max {
            *xrpow_max = *v;
        }
    }
}

/// Port of `amp_scalefac_bands()` (quantize.c:785): amplify the
/// scalefactor bands that violate the masking threshold
/// (ISO 11172-3 C.1.5.4.3.5). `distort[sfb]` is noise/masking;
/// the `noise_shaping_amp` mode selects amplifying all bands
/// over the trigger (ISO), those within 50% of the maximum on
/// the dB scale (half-dB), or exactly one band.
fn amp_scalefac_bands(
    gfc: &mut LameInternalFlags,
    cod_info: &mut GrInfo,
    distort: &[FLOAT],
    xrpow: &mut [FLOAT],
) {
    let noise_shaping_amp = gfc.cfg.noise_shaping_amp;
    let ifqstep34: FLOAT = if cod_info.quant.scalefac_scale == 0 {
        IFQSTEP34_FINE as FLOAT
    } else {
        IFQSTEP34_COARSE as FLOAT
    };

    /* compute maximum value of distort[] */
    let mut trigger: FLOAT = 0.0;
    let mut sfb = 0;
    while sfb < cod_info.granule.sfbmax {
        if trigger < distort[sfb as usize] {
            trigger = distort[sfb as usize];
        }
        sfb += 1;
    }

    match noise_shaping_amp {
        x if x == NoiseShapingAmpMode::NS_AMP_ONE_BAND as i32 => { /* amplify exactly 1 band */ }
        x if x == NoiseShapingAmpMode::NS_AMP_HALF_DB as i32 => {
            /* amplify bands within 50% of max (on db scale) */
            if trigger > 1.0f32 {
                // C: pow(trigger, .5) in double, stored to FLOAT.
                trigger = (trigger as f64).powf(0.5) as FLOAT;
            } else {
                trigger = (trigger as f64 * 0.95) as FLOAT;
            }
        }
        _ => {
            /* NS_AMP_ISO / default: amplify all bands with
             * distort > 1 */
            if trigger > 1.0f32 {
                trigger = 1.0;
            } else {
                trigger = (trigger as f64 * 0.95) as FLOAT;
            }
        }
    }

    let mut j = 0;
    let mut sfb = 0;
    while sfb < cod_info.granule.sfbmax {
        let width = cod_info.granule.width[sfb as usize];
        j += width;
        if distort[sfb as usize] >= trigger {
            if gfc.sv_qnt.substep_shaping & SubstepShapingBits::SUBSTEP_HALF_STEP as i32 != 0 {
                // C: pseudohalf[sfb] = !pseudohalf[sfb] (logical not).
                gfc.sv_qnt.pseudohalf[sfb as usize] = if gfc.sv_qnt.pseudohalf[sfb as usize] == 0 {
                    1
                } else {
                    0
                };
                if gfc.sv_qnt.pseudohalf[sfb as usize] == 0
                    && noise_shaping_amp == NoiseShapingAmpMode::NS_AMP_ONE_BAND as i32
                {
                    return;
                }
            }
            cod_info.quant.scalefac[sfb as usize] += 1;
            amp_band(
                &mut xrpow[(j - width) as usize..j as usize],
                ifqstep34,
                &mut cod_info.quant.xrpow_max,
            );

            if noise_shaping_amp == NoiseShapingAmpMode::NS_AMP_ONE_BAND as i32 {
                return;
            }
        }
        sfb += 1;
    }
}

/// Port of `inc_scalefac_scale()` (quantize.c:861, Takehiro
/// Tominaga): turn on `scalefac_scale` and adjust scalefactors
/// (odd ones are amplified by one fine step and rounded up).
fn inc_scalefac_scale(cod_info: &mut GrInfo, xrpow: &mut [FLOAT]) {
    let mut j = 0;
    let mut sfb = 0;
    while sfb < cod_info.granule.sfbmax {
        let width = cod_info.granule.width[sfb as usize];
        let mut s = cod_info.quant.scalefac[sfb as usize];
        if cod_info.quant.preflag != 0 {
            s += pretab[sfb as usize];
        }
        j += width;
        if s & 1 != 0 {
            s += 1;
            amp_band(
                &mut xrpow[(j - width) as usize..j as usize],
                IFQSTEP34_FINE as FLOAT,
                &mut cod_info.quant.xrpow_max,
            );
        }
        cod_info.quant.scalefac[sfb as usize] = s >> 1;
        sfb += 1;
    }
    cod_info.quant.preflag = 0;
    cod_info.quant.scalefac_scale = 1;
}

/// Port of `inc_subblock_gain()` (quantize.c:896, Takehiro
/// Tominaga): increase the subblock gain of short-block windows
/// whose scalefactors overflow, adjusting scalefactors and
/// `xrpow`; returns 1 when it cannot help.
fn inc_subblock_gain(gfc: &LameInternalFlags, cod_info: &mut GrInfo, xrpow: &mut [FLOAT]) -> i32 {
    /* subblock_gain can't do anything in the long block region */
    let mut sfb = 0;
    while sfb < cod_info.granule.sfb_lmax {
        if cod_info.quant.scalefac[sfb as usize] >= 16 {
            return 1;
        }
        sfb += 1;
    }

    for window in 0..3 {
        let mut s1 = 0;
        let mut s2 = 0;

        let mut sfb = cod_info.granule.sfb_lmax + window;
        while sfb < cod_info.granule.sfbdivide {
            if s1 < cod_info.quant.scalefac[sfb as usize] {
                s1 = cod_info.quant.scalefac[sfb as usize];
            }
            sfb += 3;
        }
        while sfb < cod_info.granule.sfbmax {
            if s2 < cod_info.quant.scalefac[sfb as usize] {
                s2 = cod_info.quant.scalefac[sfb as usize];
            }
            sfb += 3;
        }

        if s1 < 16 && s2 < 8 {
            continue;
        }

        if cod_info.quant.subblock_gain[window as usize] >= 7 {
            return 1;
        }

        /* even though there is no scalefactor for sfb12
         * subblock gain affects upper frequencies too, that's why
         * we have to go up to SBMAX_s */
        cod_info.quant.subblock_gain[window as usize] += 1;
        let mut j = gfc.scalefac_band.l[cod_info.granule.sfb_lmax as usize];
        let mut sfb = cod_info.granule.sfb_lmax + window;
        while sfb < cod_info.granule.sfbmax {
            let width = cod_info.granule.width[sfb as usize];
            let mut s = cod_info.quant.scalefac[sfb as usize];
            debug_assert!(s >= 0);
            s -= 4 >> cod_info.quant.scalefac_scale;
            if s >= 0 {
                cod_info.quant.scalefac[sfb as usize] = s;
                j += width * 3;
                sfb += 3;
                continue;
            }

            cod_info.quant.scalefac[sfb as usize] = 0;
            // s is negative here, so the original
            // s << (scalefac_scale + 1) was a shift of a negative
            // value; the intent is s * 2^(scalefac_scale + 1),
            // expressed as a multiply by a power of two (defined
            // and value-identical).
            let gain = GLOBAL_GAIN_UNITY + s * (1 << (cod_info.quant.scalefac_scale + 1));
            let amp = IPOW20(gain);
            j += width * (window + 1);
            amp_band(
                &mut xrpow[(j - width) as usize..j as usize],
                amp,
                &mut cod_info.quant.xrpow_max,
            );
            j += width * (3 - window - 1);
            sfb += 3;
        }

        {
            let amp = IPOW20(GLOBAL_GAIN_UNITY - 8); /* one subblock gain step */
            let width = cod_info.granule.width[sfb as usize];
            j += width * (window + 1);
            amp_band(
                &mut xrpow[(j - width) as usize..j as usize],
                amp,
                &mut cod_info.quant.xrpow_max,
            );
        }
    }
    0
}

/// Port of `balance_noise()` (quantize.c:991, Takehiro Tominaga /
/// Robert Hegemann): amplify scalefactor bands; if all are
/// already amplified return 0, if some are amplified too much try
/// `scalefac_scale`, then (short blocks) subblock gain. Returns
/// 1 when the amplified scalefactors are encodable.
fn balance_noise(
    gfc: &mut LameInternalFlags,
    cod_info: &mut GrInfo,
    distort: &[FLOAT],
    xrpow: &mut [FLOAT],
) -> i32 {
    let noise_shaping = gfc.cfg.noise_shaping;
    let subblock_gain = gfc.cfg.subblock_gain;

    amp_scalefac_bands(gfc, cod_info, distort, xrpow);

    /* check to make sure we have not amplified too much;
     * loop_break returns 0 if there is an unamplified scalefac,
     * scale_bitcount returns 0 if no scalefactors are too large */
    let mut status = loop_break(cod_info);

    if status != 0 {
        return 0; /* all bands amplified */
    }

    /* not all scalefactors have been amplified; these scalefacs
     * are possibly valid, encode them */
    status = scale_bitcount(gfc, cod_info);

    if status == 0 {
        return 1; /* amplified some bands not exceeding limits */
    }

    /* some scalefactors are too large; try setting
     * scalefac_scale = 1 */
    if noise_shaping > 1 {
        gfc.sv_qnt.pseudohalf = [0; SFBMAX];
        if cod_info.quant.scalefac_scale == 0 {
            inc_scalefac_scale(cod_info, xrpow);
            status = 0;
        } else if cod_info.granule.block_type == SHORT_TYPE && subblock_gain > 0 {
            status =
                (inc_subblock_gain(gfc, cod_info, xrpow) != 0 || loop_break(cod_info) != 0) as i32;
        }
    }

    if status == 0 {
        status = scale_bitcount(gfc, cod_info);
    }
    if status == 0 {
        1
    } else {
        0
    }
}

/// Port of `raise_gain_until_fits()` (quantize.c:1058): raise the
/// global gain until the granule needs at most `limit` bits,
/// storing each trial size in `part2_3_length`; the gain stops
/// one above `maxggain` at most. Returns 1 if the granule fits
/// at a gain of `maxggain` or less, else 0.
fn raise_gain_until_fits(
    gfc: &LameInternalFlags,
    xrpow: &[FLOAT],
    gi: &mut GrInfo,
    prev_noise: &mut CalcNoiseData,
    limit: i32,
    maxggain: i32,
) -> i32 {
    loop {
        gi.huffman.part2_3_length = count_bits(gfc, xrpow, gi, Some(&mut *prev_noise));
        if !(gi.huffman.part2_3_length > limit && gi.quant.global_gain <= maxggain) {
            break;
        }
        gi.quant.global_gain += 1;
    }
    if gi.quant.global_gain <= maxggain {
        1
    } else {
        0
    }
}

/// Port of `outer_loop()` (quantize.c:1087): the outer iteration
/// loop controls the masking conditions of all scalefactor bands
/// and computes the best scalefactors and global gain for one
/// granule within `targ_bits`, keeping the best quantization
/// found rather than the last when no distortion-free one
/// exists. Returns the best quantization's `over_count` (100 in
/// fast mode, where no noise shaping runs).
fn outer_loop(
    gfc: &mut LameInternalFlags,
    cod_info: &mut GrInfo,
    l3_xmin: &[FLOAT],
    xrpow: &mut [FLOAT; SAMPLES_PER_GRANULE],
    ch: i32,
    targ_bits: i32,
) -> i32 {
    // SessionConfig is Copy; nothing on this path mutates cfg,
    // and a copy avoids holding a borrow across &mut gfc calls.
    let cfg = gfc.cfg;
    let restore_xrpow =
        cfg.vbr == VbrMode::vbr_rh || cfg.vbr == VbrMode::vbr_mtrh || cfg.vbr == VbrMode::vbr_mt;
    let mut save_xrpow = [0.0; SAMPLES_PER_GRANULE];
    let mut distort = [0.0; SFBMAX];
    let mut best_noise_info = CalcNoiseResult::default();
    let mut prev_noise = CalcNoiseData::default();
    let mut best_part2_3_length = 9999999;

    let _ = bin_search_StepSize(gfc, cod_info, targ_bits, ch, &xrpow[..]);

    if cfg.noise_shaping == 0 {
        /* fast mode, no noise shaping, we are ready */
        return 100; /* default noise_info.over_count */
    }

    /* compute the distortion in this quantization; coefficients
     * and thresholds both l/r (or both mid/side) */
    let _ = calc_noise(
        cod_info,
        l3_xmin,
        &mut distort[..],
        &mut best_noise_info,
        Some(&mut prev_noise),
    );
    best_noise_info.bits = cod_info.huffman.part2_3_length;

    /* the trials change cod_info in place; the best one so far
     * is kept as the two pieces a trial changes */
    let mut best_huffman = cod_info.huffman;
    let mut best_quant = cod_info.quant;
    let mut best_is_current = 1;
    let mut age = 0;
    if restore_xrpow {
        save_xrpow = *xrpow;
    }

    /* BEGIN MAIN LOOP */
    loop {
        let mut noise_info = CalcNoiseResult::default();
        let mut maxggain = GLOBAL_GAIN_MAX;

        /* When quantization with no distorted bands is found,
         * allow up to X new unsuccessful tries in serial. This
         * gives us more possibilities for different quant_compare
         * modes. Much more than 3 makes not a big difference, it
         * is only slower. */
        let search_limit =
            if gfc.sv_qnt.substep_shaping & SubstepShapingBits::SUBSTEP_HALF_STEP as i32 != 0 {
                20
            } else {
                3
            };

        /* Check if the last scalefactor band is distorted. In VBR
         * mode we can't get rid of the distortion, so quit now
         * and VBR mode will try again with more bits.
         * distort[] > 1 means noise > allowed noise. */
        if gfc.sv_qnt.sfb21_extra != 0 {
            if distort[cod_info.granule.sfbmax as usize] > 1.0f32 {
                break;
            }
            if cod_info.granule.block_type == SHORT_TYPE
                && (distort[cod_info.granule.sfbmax as usize + 1] > 1.0f32
                    || distort[cod_info.granule.sfbmax as usize + 2] > 1.0f32)
            {
                break;
            }
        }

        /* try a new scalefactor combination on cod_info */
        best_is_current = 0;
        if balance_noise(gfc, cod_info, &distort[..], xrpow) == 0 {
            break;
        }
        if cod_info.quant.scalefac_scale != 0 {
            maxggain = GLOBAL_GAIN_MAX - 1; /* global_gain + scalefac_scale stays <= GLOBAL_GAIN_MAX */
        }

        /* inner_loop starts with the initial quantization step
         * computed above and slowly increases until the bits <
         * huff_bits. Thus it is important not to start with too
         * large of an initial quantization step. */
        let huff_bits = targ_bits - cod_info.quant.part2_length;
        if huff_bits <= 0 {
            break;
        }

        /* increase quantizer stepsize until needed bits are below
         * maximum */
        if raise_gain_until_fits(
            gfc,
            &xrpow[..],
            cod_info,
            &mut prev_noise,
            huff_bits,
            maxggain,
        ) == 0
        {
            break;
        }

        if best_noise_info.over_count == 0
            && raise_gain_until_fits(
                gfc,
                &xrpow[..],
                cod_info,
                &mut prev_noise,
                best_part2_3_length,
                maxggain,
            ) == 0
        {
            break;
        }

        /* compute the distortion in this quantization */
        let _ = calc_noise(
            cod_info,
            l3_xmin,
            &mut distort[..],
            &mut noise_info,
            Some(&mut prev_noise),
        );
        noise_info.bits = cod_info.huffman.part2_3_length;

        /* check if this quantization is better than our saved
         * quantization */
        let quant_comp = if cod_info.granule.block_type != SHORT_TYPE {
            cfg.quant_comp
        } else {
            cfg.quant_comp_short
        };
        let better = quant_compare(
            quant_comp,
            &best_noise_info,
            &mut noise_info,
            cod_info,
            &distort[..],
        );

        /* save data so we can restore this quantization later */
        if better != 0 {
            /* Forecast: cbr_keep_bit_budget keeps the bit limit
            for later candidates at the previous best's count
            (LAME 3.100 behaviour) instead of shrinking it to
            this one's, so CBR uses its bits. */
            best_part2_3_length = if cfg.cbr_keep_bit_budget != 0 && cfg.vbr == VbrMode::vbr_off {
                best_noise_info.bits
            } else {
                cod_info.huffman.part2_3_length
            };
            best_noise_info = noise_info;
            best_huffman = cod_info.huffman;
            best_quant = cod_info.quant;
            best_is_current = 1;
            age = 0;
            if restore_xrpow {
                save_xrpow = *xrpow;
            }
        } else if cfg.full_outer_loop == 0 {
            /* early stop? */
            age += 1;
            if age > search_limit && best_noise_info.over_count == 0 {
                break;
            }
        }

        if cod_info.quant.global_gain + cod_info.quant.scalefac_scale >= GLOBAL_GAIN_MAX {
            break;
        }
    }

    if best_is_current == 0 {
        cod_info.huffman = best_huffman;
        cod_info.quant = best_quant;
    }
    debug_assert!(cod_info.quant.global_gain + cod_info.quant.scalefac_scale <= GLOBAL_GAIN_MAX);
    /* finish up */
    if restore_xrpow {
        /* restore for reuse on next try */
        *xrpow = save_xrpow;
    } else if gfc.sv_qnt.substep_shaping & SubstepShapingBits::SUBSTEP_TRUNCATE as i32 != 0 {
        /* do the 'substep shaping' */
        trancate_smallspectrums(gfc, cod_info, l3_xmin, xrpow);
    }

    best_noise_info.over_count
}

/// Port of `iteration_finish_one()` (quantize.c:1265, Robert
/// Hegemann 2000-09-06): after the final quantization of one
/// granule/channel, try better scalefactor storage and Huffman
/// division, then update the reservoir status.
pub(crate) fn iteration_finish_one(gfc: &mut LameInternalFlags, gr: i32, ch: i32) {
    let use_best_huffman = gfc.cfg.use_best_huffman;

    /* try some better scalefac storage */
    // best_scalefac_store takes &gfc plus &mut l3_side; it reads
    // only cfg from gfc, so taking l3_side out for the call is
    // unobservable.
    let mut l3_side = std::mem::take(&mut gfc.l3_side);
    best_scalefac_store(gfc, gr, ch, &mut l3_side);
    gfc.l3_side = l3_side;

    /* best huffman_divide may save some bits too */
    if use_best_huffman == 1 {
        let mut cod_info = gfc.l3_side.tt[gr as usize][ch as usize];
        best_huffman_divide(gfc, &mut cod_info);
        gfc.l3_side.tt[gr as usize][ch as usize] = cod_info;
    }

    /* update reservoir status after FINAL quantization/bitrate */
    let cod_info = gfc.l3_side.tt[gr as usize][ch as usize];
    ResvAdjust(gfc, &cod_info);
}

/// Port of `set_masking_lower()` (quantize.c:1432): set the
/// masking_lower factor of a granule/channel from the masking
/// adjustment of its block type, minus `adjust` dB. `pub(crate)`
/// because `flame_quant.h` calls it through the `#include`.
pub(crate) fn set_masking_lower(gfc: &mut LameInternalFlags, cod_info: &GrInfo, adjust: FLOAT) {
    let masking_lower_db = if cod_info.granule.block_type != SHORT_TYPE {
        /* NORM, START or STOP type */
        gfc.sv_qnt.mask_adjust - adjust
    } else {
        gfc.sv_qnt.mask_adjust_short - adjust
    };
    // C: pow(10.0, masking_lower_db * 0.1) in double, stored to
    // FLOAT.
    gfc.sv_qnt.masking_lower = 10.0f64.powf(masking_lower_db as f64 * 0.1) as FLOAT;
}

/// Port of `VBR_old_iteration_loop()` (quantize.c:1566,
/// quantize.h) as a typed-error stub: the VBR quantizer is
/// excluded from this crate (PORTING.md), so this refuses rather
/// than silently mis-encoding. The C signature returns `void`;
/// the `Result` is the refusal channel.
pub fn VBR_old_iteration_loop(
    _gfc: &mut LameInternalFlags,
    _pe: &[[FLOAT; 2]; 2],
    _ms_ener_ratio: &[FLOAT; 2],
    _ratio: &[[IiiPsyRatio; 2]; 2],
) -> Result<(), QuantizeError> {
    Err(QuantizeError::VbrNotPorted)
}

/// Port of `VBR_new_iteration_loop()` (quantize.c:1713,
/// quantize.h) as a typed-error stub; see
/// [`VBR_old_iteration_loop`]. Its body also needs
/// `VBR_encode_frame` from the excluded `vbrquantize.c`.
pub fn VBR_new_iteration_loop(
    _gfc: &mut LameInternalFlags,
    _pe: &[[FLOAT; 2]; 2],
    _ms_ener_ratio: &[FLOAT; 2],
    _ratio: &[[IiiPsyRatio; 2]; 2],
) -> Result<(), QuantizeError> {
    Err(QuantizeError::VbrNotPorted)
}

/// Port of `ABR_iteration_loop()` (quantize.c:1976, quantize.h)
/// as a typed-error stub; see [`VBR_old_iteration_loop`].
pub fn ABR_iteration_loop(
    _gfc: &mut LameInternalFlags,
    _pe: &[[FLOAT; 2]; 2],
    _ms_ener_ratio: &[FLOAT; 2],
    _ratio: &[[IiiPsyRatio; 2]; 2],
) -> Result<(), QuantizeError> {
    Err(QuantizeError::VbrNotPorted)
}

/// Port of `CBR_iteration_loop()` (quantize.c:2056, quantize.h):
/// encode one frame of MP3 data with constant bitrate. FLAME
/// modification: when FLAME is enabled and the frame has two
/// granules, the whole frame goes to `flame_cbr_frame`
/// (flame_quant.h, ported in `flame_quant::entry`) and the stock
/// loop below does not run.
pub fn CBR_iteration_loop(
    gfc: &mut LameInternalFlags,
    pe: &[[FLOAT; 2]; 2],
    ms_ener_ratio: &[FLOAT; 2],
    ratio: &[[IiiPsyRatio; 2]; 2],
) {
    // SessionConfig is Copy; nothing on this path mutates cfg
    // before the FLAME routing decision reads it.
    let cfg = gfc.cfg;
    let mut l3_xmin = [0.0; SFBMAX];
    let mut xrpow = [0.0; SAMPLES_PER_GRANULE];
    let mut targ_bits = [0; 2];
    let mut mean_bits = 0;

    if cfg.flame.enabled != 0 && cfg.mode_gr == 2 {
        crate::flame_quant::entry::flame_cbr_frame(gfc, ratio);
        return;
    }

    let _ = ResvFrameBegin(gfc, &mut mean_bits);

    /* quantize! */
    let mut gr = 0;
    while gr < cfg.mode_gr {
        /* calculate needed bits */
        let max_bits = on_pe(gfc, pe, &mut targ_bits, mean_bits, gr, gr);

        if gfc.ov_enc.mode_ext == MpegChannelMode::MPG_MD_MS_LR as i32 {
            ms_convert(&mut gfc.l3_side, gr);
            reduce_side(
                &mut targ_bits,
                ms_ener_ratio[gr as usize],
                mean_bits,
                max_bits,
                cfg.near_mono_side_reduction,
            );
        }

        let mut ch = 0;
        while ch < cfg.channels_out {
            // GrInfo is Copy: quantize a copy while holding
            // &mut gfc, write it back before finishing (see
            // module docs for why this is unobservable).
            let mut cod_info = gfc.l3_side.tt[gr as usize][ch as usize];
            set_masking_lower(gfc, &cod_info, 0.0);

            /* init_outer_loop sets up cod_info, scalefac and
             * xrpow */
            init_outer_loop(gfc, &mut cod_info);
            if init_xrpow(gfc, &mut cod_info, &mut xrpow) != 0 {
                /* xr contains energy we will have to encode;
                 * calculate the masking abilities, find some good
                 * quantization in outer_loop */
                let _ = calc_xmin(
                    gfc,
                    &ratio[gr as usize][ch as usize],
                    &mut cod_info,
                    &mut l3_xmin[..],
                );
                let _ = outer_loop(
                    gfc,
                    &mut cod_info,
                    &l3_xmin[..],
                    &mut xrpow,
                    ch,
                    targ_bits[ch as usize],
                );
            }
            gfc.l3_side.tt[gr as usize][ch as usize] = cod_info;

            iteration_finish_one(gfc, gr, ch);
            debug_assert!(
                gfc.l3_side.tt[gr as usize][ch as usize]
                    .huffman
                    .part2_3_length
                    <= MAX_BITS_PER_CHANNEL
            );
            debug_assert!(
                gfc.l3_side.tt[gr as usize][ch as usize]
                    .huffman
                    .part2_3_length
                    <= targ_bits[ch as usize]
            );
            ch += 1;
        }
        gr += 1;
    }

    ResvFrameEnd(gfc, mean_bits);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn granule_with_xr(xr: &[FLOAT]) -> GrInfo {
        let mut gi = GrInfo::default();
        gi.granule.xr[..xr.len()].copy_from_slice(xr);
        gi.granule.max_nonzero_coeff = xr.len() as i32 - 1;
        gi
    }

    #[test]
    fn init_xrpow_core_c_computes_three_quarter_power() {
        // |x|^(3/4): 0->0, 1->1, 16->8, 81->27 (sign dropped).
        let mut gi = granule_with_xr(&[0.0, -1.0, 16.0, -81.0]);
        let mut xrpow = [9.0; SAMPLES_PER_GRANULE];
        let mut sum = -1.0;
        init_xrpow_core_c(&mut gi, &mut xrpow, 3, &mut sum);
        assert_eq!(xrpow[0], 0.0);
        assert_eq!(xrpow[1], 1.0);
        assert_eq!(xrpow[2], 8.0);
        assert_eq!(xrpow[3], 27.0);
        assert_eq!(sum, 98.0);
        assert_eq!(gi.quant.xrpow_max, 27.0);
        // Entries above upper are untouched by the core.
        assert_eq!(xrpow[4], 9.0);
    }

    #[test]
    fn init_xrpow_core_c_keeps_larger_existing_max() {
        let mut gi = granule_with_xr(&[1.0]);
        gi.quant.xrpow_max = 100.0;
        let mut xrpow = [0.0; SAMPLES_PER_GRANULE];
        let mut sum = 0.0;
        init_xrpow_core_c(&mut gi, &mut xrpow, 0, &mut sum);
        assert_eq!(gi.quant.xrpow_max, 100.0);
        assert_eq!(sum, 1.0);
    }

    #[test]
    fn init_xrpow_core_init_installs_scalar_routine() {
        let mut gfc = LameInternalFlags::default();
        assert!(gfc.init_xrpow_core.is_none());
        init_xrpow_core_init(&mut gfc);
        assert!(gfc.init_xrpow_core.is_some());
    }

    #[test]
    fn init_xrpow_silent_granule_returns_zero() {
        let mut gfc = LameInternalFlags::default();
        init_xrpow_core_init(&mut gfc);
        let mut gi = granule_with_xr(&[0.0, 0.0]);
        gi.quant.l3_enc[0] = 7;
        let mut xrpow = [9.0; SAMPLES_PER_GRANULE];
        assert_eq!(init_xrpow(&mut gfc, &mut gi, &mut xrpow), 0);
        assert_eq!(gi.quant.l3_enc[0], 0);
        assert_eq!(xrpow[0], 0.0);
        assert_eq!(xrpow[575], 0.0);
    }

    #[test]
    fn init_xrpow_with_energy_sets_pseudohalf() {
        let mut gfc = LameInternalFlags::default();
        init_xrpow_core_init(&mut gfc);
        gfc.sv_qnt.substep_shaping = SubstepShapingBits::SUBSTEP_HALF_STEP as i32;
        let mut gi = granule_with_xr(&[16.0, 0.0]);
        gi.granule.psymax = 3;
        let mut xrpow = [0.0; SAMPLES_PER_GRANULE];
        assert_eq!(init_xrpow(&mut gfc, &mut gi, &mut xrpow), 1);
        assert_eq!(xrpow[0], 8.0);
        assert_eq!(gfc.sv_qnt.pseudohalf[0], 1);
        assert_eq!(gfc.sv_qnt.pseudohalf[2], 1);
        assert_eq!(gfc.sv_qnt.pseudohalf[3], 0);
    }

    #[test]
    fn ms_convert_mid_side() {
        let mut l3_side = IiiSideInfo::default();
        l3_side.tt[0][0].granule.xr[0] = 1.0;
        l3_side.tt[0][1].granule.xr[0] = 1.0;
        l3_side.tt[0][0].granule.xr[1] = 1.0;
        l3_side.tt[0][1].granule.xr[1] = 0.0;
        ms_convert(&mut l3_side, 0);
        let s = (SQRT2 * 0.5) as FLOAT;
        assert_eq!(l3_side.tt[0][0].granule.xr[0], 2.0 * s);
        assert_eq!(l3_side.tt[0][1].granule.xr[0], 0.0);
        assert_eq!(l3_side.tt[0][0].granule.xr[1], s);
        assert_eq!(l3_side.tt[0][1].granule.xr[1], s);
    }

    #[test]
    fn floatcompare_orders_and_nan_is_equal() {
        assert_eq!(floatcompare(&1.0, &2.0), Ordering::Less);
        assert_eq!(floatcompare(&2.0, &1.0), Ordering::Greater);
        assert_eq!(floatcompare(&1.0, &1.0), Ordering::Equal);
        assert_eq!(floatcompare(&FLOAT::NAN, &1.0), Ordering::Equal);
    }

    #[test]
    fn loop_break_detects_unamplified_band() {
        let mut gi = GrInfo::default();
        gi.granule.sfbmax = 3;
        gi.granule.window = [3; SFBMAX];
        assert_eq!(loop_break(&gi), 0);
        gi.quant.scalefac[0] = 1;
        gi.quant.scalefac[1] = 1;
        gi.quant.scalefac[2] = 1;
        assert_eq!(loop_break(&gi), 1);
        // Subblock gain counts as amplification.
        gi.quant.scalefac[1] = 0;
        gi.granule.window[1] = 0;
        gi.quant.subblock_gain[0] = 1;
        assert_eq!(loop_break(&gi), 1);
    }

    #[test]
    fn klemm_noise_floors_at_1e_minus_20() {
        let mut gi = GrInfo::default();
        gi.granule.psymax = 4;
        let distort = [0.0; SFBMAX];
        // penalties(0) = log10(0.368) < 0, so the sum stays below
        // the floor.
        assert_eq!(get_klemm_noise(&distort, &gi), 1e-20);
        assert!(penalties(0.0) < 0.0);
        assert!(penalties(2.0) > 0.0);
    }

    #[test]
    fn quant_compare_modes() {
        let gi = GrInfo::default();
        let distort = [0.0; SFBMAX];
        let best = CalcNoiseResult {
            over_noise: 1.0,
            tot_noise: 2.0,
            max_noise: 0.5,
            over_count: 1,
            over_SSD: 10,
            bits: 100,
        };
        // Mode 2: lower tot_noise wins.
        let mut calc = CalcNoiseResult {
            tot_noise: 1.0,
            ..best
        };
        assert_eq!(quant_compare(2, &best, &mut calc, &gi, &distort), 1);
        calc.tot_noise = 3.0;
        assert_eq!(quant_compare(2, &best, &mut calc, &gi, &distort), 0);
        // Mode 9 (default): lower over_SSD wins, ties by bits.
        let mut calc = CalcNoiseResult {
            over_SSD: 9,
            bits: 200,
            ..best
        };
        assert_eq!(quant_compare(9, &best, &mut calc, &gi, &distort), 1);
        calc.over_SSD = 10;
        assert_eq!(quant_compare(9, &best, &mut calc, &gi, &distort), 0);
        calc.bits = 99;
        assert_eq!(quant_compare(42, &best, &mut calc, &gi, &distort), 1);
        // No distorted bands in best: calc must also use fewer bits.
        let best_clean = CalcNoiseResult {
            over_count: 0,
            ..best
        };
        let mut calc = CalcNoiseResult {
            tot_noise: 1.0,
            bits: 100,
            ..best
        };
        assert_eq!(quant_compare(2, &best_clean, &mut calc, &gi, &distort), 0);
        calc.bits = 99;
        assert_eq!(quant_compare(2, &best_clean, &mut calc, &gi, &distort), 1);
    }

    #[test]
    fn quant_compare_case8_sets_klemm_max_noise() {
        let mut gi = GrInfo::default();
        gi.granule.psymax = 2;
        let distort = [0.0; SFBMAX];
        let best = CalcNoiseResult {
            max_noise: 1.0,
            over_count: 1,
            bits: 100,
            ..CalcNoiseResult::default()
        };
        let mut calc = CalcNoiseResult {
            max_noise: 5.0,
            over_count: 1,
            bits: 100,
            ..CalcNoiseResult::default()
        };
        assert_eq!(quant_compare(8, &best, &mut calc, &gi, &distort), 1);
        assert_eq!(calc.max_noise, 1e-20f32);
    }

    #[test]
    fn amp_band_scales_and_tracks_max() {
        let mut xr = [1.0, 2.0, 0.5];
        let mut max = 1.5;
        amp_band(&mut xr, 2.0, &mut max);
        assert_eq!(xr, [2.0, 4.0, 1.0]);
        assert_eq!(max, 4.0);
    }

    #[test]
    fn inc_scalefac_scale_rounds_odd_up() {
        let mut gi = GrInfo::default();
        gi.granule.sfbmax = 3;
        gi.granule.width[0] = 2;
        gi.granule.width[1] = 2;
        gi.granule.width[2] = 2;
        gi.quant.scalefac[0] = 3; // odd: amplified, (3+1)>>1 = 2
        gi.quant.scalefac[1] = 4; // even: 4>>1 = 2
        gi.quant.scalefac[2] = 0;
        gi.quant.preflag = 0;
        let mut xrpow = [1.0; SAMPLES_PER_GRANULE];
        inc_scalefac_scale(&mut gi, &mut xrpow);
        assert_eq!(gi.quant.scalefac[0], 2);
        assert_eq!(gi.quant.scalefac[1], 2);
        assert_eq!(gi.quant.scalefac[2], 0);
        assert_eq!(gi.quant.scalefac_scale, 1);
        assert_eq!(gi.quant.preflag, 0);
        // Only the odd band's xrpow was amplified.
        assert_eq!(xrpow[0], IFQSTEP34_FINE as FLOAT);
        assert_eq!(xrpow[2], 1.0);
        assert_eq!(gi.quant.xrpow_max, IFQSTEP34_FINE as FLOAT);
    }

    #[test]
    fn set_masking_lower_uses_block_type_adjustment() {
        let mut gfc = LameInternalFlags::default();
        gfc.sv_qnt.mask_adjust = 10.0;
        gfc.sv_qnt.mask_adjust_short = 20.0;
        let mut gi = GrInfo::default();
        gi.granule.block_type = NORM_TYPE;
        set_masking_lower(&mut gfc, &gi, 0.0);
        assert_eq!(gfc.sv_qnt.masking_lower, 10.0);
        gi.granule.block_type = SHORT_TYPE;
        set_masking_lower(&mut gfc, &gi, 10.0);
        assert_eq!(gfc.sv_qnt.masking_lower, 10.0);
    }

    #[test]
    fn vbr_loops_refuse_with_typed_error() {
        let mut gfc = LameInternalFlags::default();
        let pe = [[0.0; 2]; 2];
        let ms = [0.0; 2];
        let ratio = [[IiiPsyRatio::default(); 2]; 2];
        assert_eq!(
            VBR_old_iteration_loop(&mut gfc, &pe, &ms, &ratio),
            Err(QuantizeError::VbrNotPorted)
        );
        assert_eq!(
            VBR_new_iteration_loop(&mut gfc, &pe, &ms, &ratio),
            Err(QuantizeError::VbrNotPorted)
        );
        assert_eq!(
            ABR_iteration_loop(&mut gfc, &pe, &ms, &ratio),
            Err(QuantizeError::VbrNotPorted)
        );
    }
}
