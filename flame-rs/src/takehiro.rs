//! Port of `libmp3lame/takehiro.c`: MP3 Huffman table selecting and
//! bit counting. Copyright (c) 1999-2005 Takehiro TOMINAGA,
//! (c) 2002-2005 Gabriel Bouvigne; LGPL-2.0-or-later, same as the
//! C source.
//!
//! Scalar path only. Skipped SIMD variants (all in
//! `vector/lame_intrin.h`, selected at runtime in C and producing
//! identical results): `quantize_lines_xrpow_sse2/_avx2/_avx512`,
//! `ix_max_sse2/_avx2`, `count_bit_esc_sse2/_neon`,
//! `count_bit_noESC_from3_sse2`, and the `choose_table_sse2/_avx2/
//! _neon` entry points; the `*_v` dispatchers below therefore
//! always run the scalar routine, and `huffman_init` always
//! installs `choose_table_c`. Also skipped: the
//! `TAKEHIRO_IEEE754_HACK` variant of `quantize_lines_xrpow`
//! (config.h sets it to 0 in the reference build; it uses the
//! `adj43asm` table instead of `adj43`), and the `#ifdef DEBUG`
//! `DEBUGF` warning in `mpeg2_scale_bitcount`.
//!
//! Signature adaptations, values unchanged: C pointer pairs
//! (`ix`, `end`) become slices, `int *s` bit accumulators stay
//! `&mut i32` at the `choose_table` boundary (the C code casts
//! them to `unsigned int *` internally, mirrored here), and
//! `gr_info *`/`III_side_info_t *` become `&mut` references.
//! Where C reads or writes out of bounds on invalid input, the
//! slice indexing here panics instead.

use crate::quantize_pvt::{adj43, nr_of_sfb_block, pretab, sfb_quant_step, IPOW20};
use crate::tables::{ht, largetbl, scfsi_band, t32l, t33l, table23, table56};
use crate::types::*;
use crate::util::{lame_errorf, vector_implementation};

/// One entry of `subdv_table` (takehiro.c): the anonymous C struct
/// `{ const int region0_count; const int region1_count; }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Subdv {
    region0_count: i32,
    region1_count: i32,
}

/// Port of `subdv_table` (takehiro.c): region subdivision by number
/// of scalefactor bands in the big-values region.
#[allow(non_upper_case_globals)]
const subdv_table: [Subdv; 23] = [
    Subdv {
        region0_count: 0,
        region1_count: 0,
    }, // 0 bands
    Subdv {
        region0_count: 0,
        region1_count: 0,
    }, // 1 bands
    Subdv {
        region0_count: 0,
        region1_count: 0,
    }, // 2 bands
    Subdv {
        region0_count: 0,
        region1_count: 0,
    }, // 3 bands
    Subdv {
        region0_count: 0,
        region1_count: 0,
    }, // 4 bands
    Subdv {
        region0_count: 0,
        region1_count: 1,
    }, // 5 bands
    Subdv {
        region0_count: 1,
        region1_count: 1,
    }, // 6 bands
    Subdv {
        region0_count: 1,
        region1_count: 1,
    }, // 7 bands
    Subdv {
        region0_count: 1,
        region1_count: 2,
    }, // 8 bands
    Subdv {
        region0_count: 2,
        region1_count: 2,
    }, // 9 bands
    Subdv {
        region0_count: 2,
        region1_count: 3,
    }, // 10 bands
    Subdv {
        region0_count: 2,
        region1_count: 3,
    }, // 11 bands
    Subdv {
        region0_count: 3,
        region1_count: 4,
    }, // 12 bands
    Subdv {
        region0_count: 3,
        region1_count: 4,
    }, // 13 bands
    Subdv {
        region0_count: 3,
        region1_count: 4,
    }, // 14 bands
    Subdv {
        region0_count: 4,
        region1_count: 5,
    }, // 15 bands
    Subdv {
        region0_count: 4,
        region1_count: 5,
    }, // 16 bands
    Subdv {
        region0_count: 4,
        region1_count: 6,
    }, // 17 bands
    Subdv {
        region0_count: 5,
        region1_count: 6,
    }, // 18 bands
    Subdv {
        region0_count: 5,
        region1_count: 6,
    }, // 19 bands
    Subdv {
        region0_count: 5,
        region1_count: 7,
    }, // 20 bands
    Subdv {
        region0_count: 6,
        region1_count: 7,
    }, // 21 bands
    Subdv {
        region0_count: 6,
        region1_count: 7,
    }, // 22 bands
];

/// Port of `quantize_lines_xrpow_01` (takehiro.c): quantize lines
/// known to land in {0, 1}. `xr.len()` is the C `l`, asserted
/// positive and even there.
fn quantize_lines_xrpow_01(istep: FLOAT, xr: &[FLOAT], ix: &mut [i32]) {
    let compareval0: FLOAT = (1.0f32 - 0.4054f32) / istep;
    debug_assert!(!xr.is_empty());
    debug_assert!(xr.len() % 2 == 0);
    let mut i = 0;
    while i < xr.len() {
        let xr_0 = xr[i];
        let xr_1 = xr[i + 1];
        ix[i] = i32::from(compareval0 <= xr_0);
        ix[i + 1] = i32::from(compareval0 <= xr_1);
        i += 2;
    }
}

/// Port of `quantize_lines_xrpow` (takehiro.c), the
/// `!TAKEHIRO_IEEE754_HACK` formulation: truncation toward zero
/// (`XRPOW_FTOI`) against `adj43` (`QUANTFAC`). Processes pairs,
/// so an odd trailing line is left untouched, as in C. The
/// four-at-a-time unrolling in C is scheduling only; the
/// per-line arithmetic order is preserved exactly.
fn quantize_lines_xrpow(istep: FLOAT, xr: &[FLOAT], ix: &mut [i32]) {
    debug_assert!(!xr.is_empty());
    // C: l = l >> 1 pairs, in groups of two pairs plus a remainder.
    let pairs = xr.len() >> 1;
    let mut i = 0;
    while i < pairs * 2 {
        let mut x = xr[i] * istep;
        let rx = x as i32;
        x += adj43[rx as usize];
        ix[i] = x as i32;
        i += 1;
    }
}

/// Port of `quantize_lines_xrpow_v` (takehiro.c): vector dispatch
/// in C, scalar here (see module docs).
fn quantize_lines_xrpow_v(istep: FLOAT, xr: &[FLOAT], ix: &mut [i32], _impl: VectorImpl) {
    quantize_lines_xrpow(istep, xr, ix);
}

/// Port of `quantize_xrpow` (takehiro.c): select which lines to
/// quantize (skipping the zero tail and reusing `prev_noise`
/// bands) and call the proper quantization function. `xp` is the
/// granule spectrum, `pi` its `l3_enc`; pointer offsets in C are
/// indices here.
#[allow(clippy::too_many_arguments)]
fn quantize_xrpow(
    xp: &[FLOAT],
    pi: &mut [i32],
    istep: FLOAT,
    cod_info: &GrInfo,
    prev_noise: Option<&CalcNoiseData>,
    vector_impl: VectorImpl,
) {
    // quantize on xr^(3/4) instead of xr
    let mut j: i32 = 0;
    let mut accumulate: i32 = 0;
    let mut accumulate01: i32 = 0;
    // C iData / xp cursors and acc_iData / acc_xp run starts.
    let mut i_data: usize = 0;
    let mut xp_idx: usize = 0;
    let mut acc_i_data: usize = 0;
    let mut acc_xp: usize = 0;

    // Reusing previously computed data does not seems to work if
    // global gain is changed (C comment).
    let prev_data_use = match prev_noise {
        Some(prev) => cod_info.quant.global_gain == prev.global_gain,
        None => false,
    };

    let sfbmax: i32 = if cod_info.granule.block_type == SHORT_TYPE {
        SFBMAX as i32 - 1
    } else {
        SBMAX_l as i32 - 1
    };

    let mut sfb: i32 = 0;
    while sfb <= sfbmax {
        let mut step: i32 = -1;

        if prev_data_use || cod_info.granule.block_type == NORM_TYPE {
            step = sfb_quant_step(cod_info, sfb);
        }
        debug_assert!(cod_info.granule.width[sfb as usize] >= 0);
        if prev_data_use && prev_noise.map(|prev| prev.step[sfb as usize]) == Some(step) {
            // do not recompute this part, but compute accumulated
            // lines
            if accumulate != 0 {
                let l = accumulate as usize;
                quantize_lines_xrpow_v(
                    istep,
                    &xp[acc_xp..acc_xp + l],
                    &mut pi[acc_i_data..acc_i_data + l],
                    vector_impl,
                );
                accumulate = 0;
            }
            if accumulate01 != 0 {
                let l = accumulate01 as usize;
                quantize_lines_xrpow_01(
                    istep,
                    &xp[acc_xp..acc_xp + l],
                    &mut pi[acc_i_data..acc_i_data + l],
                );
                accumulate01 = 0;
            }
        } else {
            // should compute this part
            let mut l: i32 = cod_info.granule.width[sfb as usize];

            if j + cod_info.granule.width[sfb as usize] > cod_info.granule.max_nonzero_coeff {
                // do not compute upper zero part
                let usefullsize = cod_info.granule.max_nonzero_coeff - j + 1;
                let mnc = cod_info.granule.max_nonzero_coeff as usize;
                pi[mnc..SAMPLES_PER_GRANULE].fill(0);
                l = usefullsize;

                if l < 0 {
                    l = 0;
                }

                // no need to compute higher sfb values
                sfb = sfbmax + 1;
            }

            // accumulate lines to quantize
            if accumulate == 0 && accumulate01 == 0 {
                acc_i_data = i_data;
                acc_xp = xp_idx;
            }
            // the "upper zero part" shortcut above puts sfb past
            // sfbmax, and the previous-noise cache has no entry
            // for that index
            let use_01 = match prev_noise {
                Some(prev) => {
                    sfb <= sfbmax
                        && prev.sfb_count1 > 0
                        && sfb >= prev.sfb_count1
                        && prev.step[sfb as usize] > 0
                        && step >= prev.step[sfb as usize]
                }
                None => false,
            };
            if use_01 {
                if accumulate != 0 {
                    let n = accumulate as usize;
                    quantize_lines_xrpow_v(
                        istep,
                        &xp[acc_xp..acc_xp + n],
                        &mut pi[acc_i_data..acc_i_data + n],
                        vector_impl,
                    );
                    accumulate = 0;
                    acc_i_data = i_data;
                    acc_xp = xp_idx;
                }
                accumulate01 += l;
            } else {
                if accumulate01 != 0 {
                    let n = accumulate01 as usize;
                    quantize_lines_xrpow_01(
                        istep,
                        &xp[acc_xp..acc_xp + n],
                        &mut pi[acc_i_data..acc_i_data + n],
                    );
                    accumulate01 = 0;
                    acc_i_data = i_data;
                    acc_xp = xp_idx;
                }
                accumulate += l;
            }

            if l <= 0 {
                // rh: 20040215, may happen due to "prev_data_use"
                // optimization
                if accumulate01 != 0 {
                    let n = accumulate01 as usize;
                    quantize_lines_xrpow_01(
                        istep,
                        &xp[acc_xp..acc_xp + n],
                        &mut pi[acc_i_data..acc_i_data + n],
                    );
                    accumulate01 = 0;
                }
                if accumulate != 0 {
                    let n = accumulate as usize;
                    quantize_lines_xrpow_v(
                        istep,
                        &xp[acc_xp..acc_xp + n],
                        &mut pi[acc_i_data..acc_i_data + n],
                        vector_impl,
                    );
                    accumulate = 0;
                }

                break; // ends for-loop
            }
        }
        if sfb <= sfbmax {
            i_data += cod_info.granule.width[sfb as usize] as usize;
            xp_idx += cod_info.granule.width[sfb as usize] as usize;
            j += cod_info.granule.width[sfb as usize];
        }
        sfb += 1;
    }
    if accumulate != 0 {
        // last data part
        let n = accumulate as usize;
        quantize_lines_xrpow_v(
            istep,
            &xp[acc_xp..acc_xp + n],
            &mut pi[acc_i_data..acc_i_data + n],
            vector_impl,
        );
    }
    if accumulate01 != 0 {
        // last data part
        let n = accumulate01 as usize;
        quantize_lines_xrpow_01(
            istep,
            &xp[acc_xp..acc_xp + n],
            &mut pi[acc_i_data..acc_i_data + n],
        );
    }
}

/// Port of `ix_max` (takehiro.c): maximum of the region, read in
/// pairs (an odd trailing value is not read, as in C).
fn ix_max(ix: &[i32]) -> i32 {
    let mut max1: i32 = 0;
    let mut max2: i32 = 0;
    let mut i = 0;
    // C do-while: the region is never empty at call sites.
    loop {
        let x1 = ix[i];
        let x2 = ix[i + 1];
        if max1 < x1 {
            max1 = x1;
        }
        if max2 < x2 {
            max2 = x2;
        }
        i += 2;
        if i >= ix.len() {
            break;
        }
    }
    if max1 < max2 {
        max1 = max2;
    }
    max1
}

/// Port of `ix_max_v` (takehiro.c): vector dispatch in C, scalar
/// here (see module docs).
fn ix_max_v(ix: &[i32], _impl: VectorImpl) -> i32 {
    ix_max(ix)
}

/// Port of `count_bit_ESC` (takehiro.c): bit count for the two
/// candidate ESC (linbits) tables `t1`/`t2`; adds the cheaper
/// count to `s` and returns its table. The two counts are packed
/// into the high/low halves of one `unsigned int` in C, mirrored
/// with `u32` here.
#[allow(non_snake_case)]
fn count_bit_ESC(ix: &[i32], mut t1: i32, t2: i32, s: &mut u32, _impl: VectorImpl) -> i32 {
    // ESC-table is used
    let linbits: u32 = ht[t1 as usize].xlen * 65536 + ht[t2 as usize].xlen;
    let mut sum: u32 = 0;

    let mut i = 0;
    loop {
        let mut x = ix[i] as u32;
        let mut y = ix[i + 1] as u32;

        if x >= 15 {
            x = 15;
            sum += linbits;
        }
        if y >= 15 {
            y = 15;
            sum += linbits;
        }
        x <<= 4;
        x += y;
        sum += largetbl[x as usize];
        i += 2;
        if i >= ix.len() {
            break;
        }
    }

    let sum2 = sum & 0xffff;
    sum >>= 16;

    if sum > sum2 {
        sum = sum2;
        t1 = t2;
    }

    *s += sum;
    t1
}

/// Port of `count_bit_noESC` (takehiro.c): region maximum is 1,
/// table 1 is the only candidate.
#[allow(non_snake_case)]
fn count_bit_noESC(ix: &[i32], _mx: i32, s: &mut u32, _impl: VectorImpl) -> i32 {
    // No ESC-words
    let mut sum1: u32 = 0;
    let hlen1 = ht[1].hlen;

    let mut i = 0;
    loop {
        let x0 = ix[i] as usize;
        let x1 = ix[i + 1] as usize;
        sum1 += hlen1[x0 + x0 + x1] as u32;
        i += 2;
        if i >= ix.len() {
            break;
        }
    }

    *s += sum1;
    1
}

/// Port of `huf_tbl_noESC` (takehiro.c): first candidate table by
/// region maximum (index `max - 1`).
#[allow(non_upper_case_globals)]
const huf_tbl_noESC: [i32; 15] = [1, 2, 5, 7, 7, 10, 10, 13, 13, 13, 13, 13, 13, 13, 13];

/// Port of `count_bit_noESC_from2` (takehiro.c): two candidate
/// tables, counts packed into one `unsigned int` via the combined
/// `table23`/`table56` length tables.
#[allow(non_snake_case)]
fn count_bit_noESC_from2(ix: &[i32], max: i32, s: &mut u32, _impl: VectorImpl) -> i32 {
    let mut t1 = huf_tbl_noESC[(max - 1) as usize];
    // No ESC-words
    let xlen = ht[t1 as usize].xlen;
    let table: &[u32] = if t1 == 2 { &table23 } else { &table56 };
    let mut sum: u32 = 0;

    let mut i = 0;
    loop {
        let x0 = ix[i] as u32;
        let x1 = ix[i + 1] as u32;
        sum += table[(x0 * xlen + x1) as usize];
        i += 2;
        if i >= ix.len() {
            break;
        }
    }

    let sum2 = sum & 0xffff;
    sum >>= 16;

    if sum > sum2 {
        sum = sum2;
        t1 += 1;
    }

    *s += sum;
    t1
}

/// Port of `count_bit_noESC_from3` (takehiro.c): three candidate
/// tables counted in parallel.
#[allow(non_snake_case)]
fn count_bit_noESC_from3(ix: &[i32], max: i32, s: &mut u32, _impl: VectorImpl) -> i32 {
    let t1 = huf_tbl_noESC[(max - 1) as usize];
    // No ESC-words
    let mut sum1: u32 = 0;
    let mut sum2: u32 = 0;
    let mut sum3: u32 = 0;
    let xlen = ht[t1 as usize].xlen;
    let hlen1 = ht[t1 as usize].hlen;
    let hlen2 = ht[(t1 + 1) as usize].hlen;
    let hlen3 = ht[(t1 + 2) as usize].hlen;

    let mut i = 0;
    loop {
        let x0 = ix[i] as u32;
        let x1 = ix[i + 1] as u32;
        let x = (x0 * xlen + x1) as usize;
        sum1 += hlen1[x] as u32;
        sum2 += hlen2[x] as u32;
        sum3 += hlen3[x] as u32;
        i += 2;
        if i >= ix.len() {
            break;
        }
    }

    let mut t = t1;
    if sum1 > sum2 {
        sum1 = sum2;
        t += 1;
    }
    if sum1 > sum3 {
        sum1 = sum3;
        t = t1 + 2;
    }
    *s += sum1;

    t
}

/// Port of `count_bit_null` (takehiro.c): region maximum is 0,
/// no table, no bits.
fn count_bit_null(_ix: &[i32], _max: i32, _s: &mut u32, _impl: VectorImpl) -> i32 {
    0
}

/// Port of `count_fnc` (takehiro.c): the counting routines take
/// the implementation to run rather than being selected by it, so
/// that the map from a region's maximum to its routine stays the
/// single table below however many tiers exist.
type CountFnc = fn(&[i32], i32, &mut u32, VectorImpl) -> i32;

/// Port of `count_fncs` (takehiro.c), indexed by region maximum.
#[allow(non_upper_case_globals)]
const count_fncs: [CountFnc; 16] = [
    count_bit_null,
    count_bit_noESC,
    count_bit_noESC_from2,
    count_bit_noESC_from2,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
    count_bit_noESC_from3,
];

/// Port of `choose_table_x` (takehiro.c): choose the Huffman
/// table that will encode the region with the fewest bits, adding
/// the count to `s`. Contains knowledge about the sizes and
/// characteristics of the Huffman tables as defined in the IS
/// (Table B.7), and will not work with arbitrary tables.
fn choose_table_x(ix: &[i32], s: &mut i32, vector_impl: VectorImpl) -> i32 {
    // C casts the int* accumulator to unsigned int*.
    let mut su = *s as u32;
    let mut max = ix_max_v(ix, vector_impl) as u32;

    if max <= 15 {
        let choice = count_fncs[max as usize](ix, max as i32, &mut su, vector_impl);
        *s = su as i32;
        return choice;
    }
    // try tables with linbits
    if max > IXMAX_VAL as u32 {
        *s = LARGE_BITS;
        return -1;
    }
    max -= 15;
    let mut choice2 = 24;
    while choice2 < 32 {
        if ht[choice2 as usize].linmax >= max {
            break;
        }
        choice2 += 1;
    }

    let mut choice = choice2 - 8;
    while choice < 24 {
        if ht[choice as usize].linmax >= max {
            break;
        }
        choice += 1;
    }
    let choice = count_bit_ESC(ix, choice, choice2, &mut su, vector_impl);
    *s = su as i32;
    choice
}

/// Port of `choose_table_c` (takehiro.c): the scalar entry point,
/// one per implementation in C so the choice is made once when
/// the encoder starts rather than at every region. Matches
/// [`ChooseTableFn`], the type of `gfc.choose_table`.
pub fn choose_table_c(ix: &[i32], s: &mut i32) -> i32 {
    choose_table_x(ix, s, VectorImpl::VECTOR_IMPL_NONE)
}

/// The `gfc->choose_table(...)` call sites of takehiro.c.
/// `huffman_init` installs the routine before any encode; if it
/// has not run, the scalar routine is used, which is what C
/// installs first and is result-identical to every SIMD tier.
fn choose_table(gfc: &LameInternalFlags, ix: &[i32], s: &mut i32) -> i32 {
    match gfc.choose_table {
        Some(f) => f(ix, s),
        None => choose_table_c(ix, s),
    }
}

/// Port of `noquant_count_bits` (takehiro.c): count the bits for
/// the already-quantized `gi.quant.l3_enc`, filling the Huffman
/// region/table fields of `gi`.
pub fn noquant_count_bits(
    gfc: &LameInternalFlags,
    gi: &mut GrInfo,
    mut prev_noise: Option<&mut CalcNoiseData>,
) -> i32 {
    let cfg = &gfc.cfg;
    // C initializes bits = 0, then overwrites it with a1 below
    // before any read.
    let mut bits: i32;
    let ix = gi.quant.l3_enc;

    let mut i: i32 = Min(
        SAMPLES_PER_GRANULE as i32,
        ((gi.granule.max_nonzero_coeff + 2) >> 1) << 1,
    );

    if let Some(prev) = prev_noise.as_deref_mut() {
        prev.sfb_count1 = 0;
    }

    // Determine count1 region
    while i > 1 {
        if ix[(i - 1) as usize] | ix[(i - 2) as usize] != 0 {
            break;
        }
        i -= 2;
    }
    gi.huffman.count1 = i;

    // Determines the number of bits to encode the quadruples.
    let mut a1: i32 = 0;
    let mut a2: i32 = 0;
    while i > 3 {
        let x4 = ix[(i - 4) as usize];
        let x3 = ix[(i - 3) as usize];
        let x2 = ix[(i - 2) as usize];
        let x1 = ix[(i - 1) as usize];
        // hack to check if all values <= 1
        if (x4 | x3 | x2 | x1) as u32 > 1 {
            break;
        }

        let p = (((x4 * 2 + x3) * 2 + x2) * 2 + x1) as usize;
        a1 += t32l[p] as i32;
        a2 += t33l[p] as i32;
        i -= 4;
    }

    bits = a1;
    gi.huffman.count1table_select = 0;
    if a1 > a2 {
        bits = a2;
        gi.huffman.count1table_select = 1;
    }

    gi.huffman.count1bits = bits;
    gi.huffman.big_values = i;
    if i == 0 {
        return bits;
    }

    if gi.granule.block_type == SHORT_TYPE {
        a1 = 3 * gfc.scalefac_band.s[3];
        if a1 > gi.huffman.big_values {
            a1 = gi.huffman.big_values;
        }
        a2 = gi.huffman.big_values;
    } else if gi.granule.block_type == NORM_TYPE {
        // reads bv_scf[i-2] and bv_scf[i-1] of SAMPLES_PER_GRANULE
        debug_assert!(i >= 2 && i <= SAMPLES_PER_GRANULE as i32);
        a1 = gfc.sv_qnt.bv_scf[(i - 2) as usize] as i32;
        gi.huffman.region0_count = a1;
        a2 = gfc.sv_qnt.bv_scf[(i - 1) as usize] as i32;
        gi.huffman.region1_count = a2;

        debug_assert!(a1 + a2 + 2 < SBPSY_l as i32);
        a2 = gfc.scalefac_band.l[(a1 + a2 + 2) as usize];
        a1 = gfc.scalefac_band.l[(a1 + 1) as usize];
        if a2 < i {
            gi.huffman.table_select[2] = choose_table(gfc, &ix[a2 as usize..i as usize], &mut bits);
        }
    } else {
        gi.huffman.region0_count = SWITCHED_REGION0_COUNT;
        gi.huffman.region1_count = SBMAX_l as i32 - 1 - SWITCHED_REGION0_COUNT - 1;
        a1 = gfc.scalefac_band.l[(SWITCHED_REGION0_COUNT + 1) as usize];
        a2 = i;
        if a1 > a2 {
            a1 = a2;
        }
    }

    // have to allow for the case when bigvalues < region0 < region1
    // (and region0, region1 are ignored)
    a1 = Min(a1, i);
    a2 = Min(a2, i);

    debug_assert!(a1 >= 0);
    debug_assert!(a2 >= 0);

    // Count the number of bits necessary to code the bigvalues
    // region.
    if 0 < a1 {
        gi.huffman.table_select[0] = choose_table(gfc, &ix[..a1 as usize], &mut bits);
    }
    if a1 < a2 {
        gi.huffman.table_select[1] = choose_table(gfc, &ix[a1 as usize..a2 as usize], &mut bits);
    }
    if cfg.use_best_huffman == 2 {
        gi.huffman.part2_3_length = bits;
        best_huffman_divide(gfc, gi);
        bits = gi.huffman.part2_3_length;
    }

    if let Some(prev) = prev_noise {
        if gi.granule.block_type == NORM_TYPE {
            let mut sfb: i32 = 0;
            while gfc.scalefac_band.l[sfb as usize] < gi.huffman.big_values {
                sfb += 1;
            }
            prev.sfb_count1 = sfb;
        }
    }

    bits
}

/// Port of `count_bits` (takehiro.c): quantize `xr` into
/// `gi.quant.l3_enc` at the granule's global gain, then count
/// bits. Returns `LARGE_BITS` when the spectrum is too large to
/// quantize.
pub fn count_bits(
    gfc: &LameInternalFlags,
    xr: &[FLOAT],
    gi: &mut GrInfo,
    prev_noise: Option<&mut CalcNoiseData>,
) -> i32 {
    // since quantize_xrpow uses table lookup, we need to check
    // this first:
    let w: FLOAT = IXMAX_VAL as FLOAT / IPOW20(gi.quant.global_gain);

    if gi.quant.xrpow_max > w {
        return LARGE_BITS;
    }

    // C passes gi both as cod_info (read) and via ix (written);
    // GrInfo is Copy, so the read side is a snapshot.
    let cod_info = *gi;
    quantize_xrpow(
        xr,
        &mut gi.quant.l3_enc,
        IPOW20(gi.quant.global_gain),
        &cod_info,
        prev_noise.as_deref(),
        vector_implementation(gfc),
    );

    if gfc.sv_qnt.substep_shaping & SubstepShapingBits::SUBSTEP_HALF_STEP as i32 != 0 {
        let mut j: i32 = 0;
        // 0.634521682242439 = 0.5946*2**(.5*0.1875)
        let gain = gi.quant.global_gain + gi.quant.scalefac_scale;
        // C: double literal / FLOAT, assigned to FLOAT.
        let roundfac: FLOAT = (0.634521682242439f64 / IPOW20(gain) as f64) as FLOAT;
        for sfb in 0..gi.granule.sfbmax {
            let width = gi.granule.width[sfb as usize];
            debug_assert!(width >= 0);
            if gfc.sv_qnt.pseudohalf[sfb as usize] == 0 {
                j += width;
            } else {
                let mut k = j;
                j += width;
                while k < j {
                    if xr[k as usize] < roundfac {
                        gi.quant.l3_enc[k as usize] = 0;
                    }
                    k += 1;
                }
            }
        }
    }
    noquant_count_bits(gfc, gi, prev_noise)
}

/// Port of `REGION_COUNT_SUMS` (takehiro.c): entries of the
/// tables kept per region0_count + region1_count.
const REGION_COUNT_SUMS: usize = (REGION0_COUNT_LIMIT - 1 + REGION1_COUNT_LIMIT - 1 + 1) as usize;

/// Port of `recalc_divide_init` (takehiro.c): for each
/// region0+region1 sum, the cheapest two-region split.
#[allow(clippy::too_many_arguments)]
fn recalc_divide_init(
    gfc: &LameInternalFlags,
    cod_info: &GrInfo,
    ix: &[i32],
    r01_bits: &mut [i32],
    r01_div: &mut [i32],
    r0_tbl: &mut [i32],
    r1_tbl: &mut [i32],
) {
    let bigv = cod_info.huffman.big_values;

    for e in r01_bits.iter_mut() {
        *e = LARGE_BITS;
    }

    for r0 in 0..REGION0_COUNT_LIMIT {
        let a1 = gfc.scalefac_band.l[(r0 + 1) as usize];
        if a1 >= bigv {
            break;
        }
        let mut r0bits: i32 = 0;
        let r0t = choose_table(gfc, &ix[..a1 as usize], &mut r0bits);

        for r1 in 0..REGION1_COUNT_LIMIT {
            let a2 = gfc.scalefac_band.l[(r0 + r1 + 2) as usize];
            if a2 >= bigv {
                break;
            }

            let mut bits = r0bits;
            let r1t = choose_table(gfc, &ix[a1 as usize..a2 as usize], &mut bits);
            if r01_bits[(r0 + r1) as usize] > bits {
                r01_bits[(r0 + r1) as usize] = bits;
                r01_div[(r0 + r1) as usize] = r0;
                r0_tbl[(r0 + r1) as usize] = r0t;
                r1_tbl[(r0 + r1) as usize] = r1t;
            }
        }
    }
}

/// Port of `recalc_divide_sub` (takehiro.c): try every third
/// region start against the precomputed two-region splits,
/// keeping the best in `gi.huffman`.
#[allow(clippy::too_many_arguments)]
fn recalc_divide_sub(
    gfc: &LameInternalFlags,
    huffman2: &GrHuffman,
    gi: &mut GrInfo,
    ix: &[i32],
    r01_bits: &[i32],
    r01_div: &[i32],
    r0_tbl: &[i32],
    r1_tbl: &[i32],
) {
    let bigv = huffman2.big_values;

    let mut r2: i32 = 2;
    while r2 < SBMAX_l as i32 + 1 {
        let a2 = gfc.scalefac_band.l[r2 as usize];
        if a2 >= bigv {
            break;
        }

        let mut bits = r01_bits[(r2 - 2) as usize] + huffman2.count1bits;
        if gi.huffman.part2_3_length <= bits {
            break;
        }

        let r2t = choose_table(gfc, &ix[a2 as usize..bigv as usize], &mut bits);
        if gi.huffman.part2_3_length <= bits {
            r2 += 1;
            continue;
        }

        gi.huffman = *huffman2;
        gi.huffman.part2_3_length = bits;
        gi.huffman.region0_count = r01_div[(r2 - 2) as usize];
        gi.huffman.region1_count = r2 - 2 - r01_div[(r2 - 2) as usize];
        gi.huffman.table_select[0] = r0_tbl[(r2 - 2) as usize];
        gi.huffman.table_select[1] = r1_tbl[(r2 - 2) as usize];
        gi.huffman.table_select[2] = r2t;
        r2 += 1;
    }
}

/// Port of `best_huffman_divide` (takehiro.c): re-calculate the
/// best region division (and count1 boundary); the saved bits
/// are kept in the bit reservoir.
pub fn best_huffman_divide(gfc: &LameInternalFlags, gi: &mut GrInfo) {
    let cfg = &gfc.cfg;
    let ix = gi.quant.l3_enc;

    let mut r01_bits = [0i32; REGION_COUNT_SUMS];
    let mut r01_div = [0i32; REGION_COUNT_SUMS];
    let mut r0_tbl = [0i32; REGION_COUNT_SUMS];
    let mut r1_tbl = [0i32; REGION_COUNT_SUMS];

    // SHORT BLOCK stuff fails for MPEG2
    if gi.granule.block_type == SHORT_TYPE && cfg.mode_gr == 1 {
        return;
    }

    let mut huffman2 = gi.huffman;
    if gi.granule.block_type == NORM_TYPE {
        recalc_divide_init(
            gfc,
            gi,
            &ix,
            &mut r01_bits,
            &mut r01_div,
            &mut r0_tbl,
            &mut r1_tbl,
        );
        recalc_divide_sub(
            gfc, &huffman2, gi, &ix, &r01_bits, &r01_div, &r0_tbl, &r1_tbl,
        );
    }

    let mut i = huffman2.big_values;
    if i == 0 || (ix[(i - 2) as usize] | ix[(i - 1) as usize]) as u32 > 1 {
        return;
    }

    i = gi.huffman.count1 + 2;
    if i > SAMPLES_PER_GRANULE as i32 {
        return;
    }

    // Determines the number of bits to encode the quadruples.
    huffman2 = gi.huffman;
    huffman2.count1 = i;
    let mut a1: i32 = 0;
    let mut a2: i32 = 0;

    debug_assert!(i <= SAMPLES_PER_GRANULE as i32);

    while i > huffman2.big_values {
        let p = (((ix[(i - 4) as usize] * 2 + ix[(i - 3) as usize]) * 2 + ix[(i - 2) as usize]) * 2
            + ix[(i - 1) as usize]) as usize;
        a1 += t32l[p] as i32;
        a2 += t33l[p] as i32;
        i -= 4;
    }
    huffman2.big_values = i;

    huffman2.count1table_select = 0;
    if a1 > a2 {
        a1 = a2;
        huffman2.count1table_select = 1;
    }

    huffman2.count1bits = a1;

    if gi.granule.block_type == NORM_TYPE {
        recalc_divide_sub(
            gfc, &huffman2, gi, &ix, &r01_bits, &r01_div, &r0_tbl, &r1_tbl,
        );
    } else {
        // Count the number of bits necessary to code the
        // bigvalues region.
        huffman2.part2_3_length = a1;
        let mut bits = huffman2.part2_3_length;
        a1 = gfc.scalefac_band.l[(SWITCHED_REGION0_COUNT + 1) as usize];
        if a1 > i {
            a1 = i;
        }
        if a1 > 0 {
            huffman2.table_select[0] = choose_table(gfc, &ix[..a1 as usize], &mut bits);
        }
        if i > a1 {
            huffman2.table_select[1] = choose_table(gfc, &ix[a1 as usize..i as usize], &mut bits);
        }
        huffman2.part2_3_length = bits;
        if gi.huffman.part2_3_length > huffman2.part2_3_length {
            gi.huffman = huffman2;
        }
    }
}

/// Port of `slen1_n` (takehiro.c): scalefactor value limits of
/// the first slen group, by scalefac_compress.
#[allow(non_upper_case_globals)]
const slen1_n: [i32; 16] = [1, 1, 1, 1, 8, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16];
/// Port of `slen2_n` (takehiro.c): second slen group.
#[allow(non_upper_case_globals)]
const slen2_n: [i32; 16] = [1, 2, 4, 8, 1, 2, 4, 8, 2, 4, 8, 2, 4, 8, 4, 8];
/// Port of `slen1_tab` (takehiro.c, declared in quantize_pvt.h):
/// bits per scalefactor in the first group.
#[allow(non_upper_case_globals)]
pub const slen1_tab: [i32; 16] = [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
/// Port of `slen2_tab` (takehiro.c, declared in quantize_pvt.h):
/// bits per scalefactor in the second group.
#[allow(non_upper_case_globals)]
pub const slen2_tab: [i32; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3];

/// Port of `scfsi_calc` (takehiro.c): mark scalefactor bands
/// shared between granules (scfsi) and pick the cheapest
/// scalefac_compress for granule 1 of channel `ch`.
fn scfsi_calc(ch: i32, l3_side: &mut IiiSideInfo) {
    let ch = ch as usize;
    // C: gi = &tt[1][ch] (written), g0 = &tt[0][ch] (read).
    let (first, rest) = l3_side.tt.split_at_mut(1);
    let g0 = &first[0][ch];
    let gi = &mut rest[0][ch];

    for i in 0..scfsi_band.len() - 1 {
        let mut sfb = scfsi_band[i];
        while sfb < scfsi_band[i + 1] {
            if g0.quant.scalefac[sfb as usize] != gi.quant.scalefac[sfb as usize]
                && gi.quant.scalefac[sfb as usize] >= 0
            {
                break;
            }
            sfb += 1;
        }
        if sfb == scfsi_band[i + 1] {
            let mut sfb = scfsi_band[i];
            while sfb < scfsi_band[i + 1] {
                gi.quant.scalefac[sfb as usize] = SCALEFAC_SCFSI;
                sfb += 1;
            }
            l3_side.scfsi[ch][i] = 1;
        }
    }

    let mut s1: i32 = 0;
    let mut c1: i32 = 0;
    let mut sfb: i32 = 0;
    while sfb < 11 {
        if gi.quant.scalefac[sfb as usize] != SCALEFAC_SCFSI {
            c1 += 1;
            if s1 < gi.quant.scalefac[sfb as usize] {
                s1 = gi.quant.scalefac[sfb as usize];
            }
        }
        sfb += 1;
    }

    let mut s2: i32 = 0;
    let mut c2: i32 = 0;
    while sfb < SBPSY_l as i32 {
        if gi.quant.scalefac[sfb as usize] != SCALEFAC_SCFSI {
            c2 += 1;
            if s2 < gi.quant.scalefac[sfb as usize] {
                s2 = gi.quant.scalefac[sfb as usize];
            }
        }
        sfb += 1;
    }

    for i in 0..16usize {
        if s1 < slen1_n[i] && s2 < slen2_n[i] {
            let c = slen1_tab[i] * c1 + slen2_tab[i] * c2;
            if gi.quant.part2_length > c {
                gi.quant.part2_length = c;
                gi.quant.scalefac_compress = i as i32;
            }
        }
    }
}

/// Port of `best_scalefac_store` (takehiro.c): find the optimal
/// way to store the scalefactors. Only call this routine after
/// final scalefactors have been chosen and the channel/granule
/// will not be re-encoded.
pub fn best_scalefac_store(gfc: &LameInternalFlags, gr: i32, ch: i32, l3_side: &mut IiiSideInfo) {
    let cfg = &gfc.cfg;
    let (gr, ch) = (gr as usize, ch as usize);
    // use scalefac_scale if we can
    let mut recalc: i32 = 0;

    {
        let gi = &mut l3_side.tt[gr][ch];
        // remove scalefacs from bands with ix=0. This idea comes
        // from the AAC ISO docs. added mt 3/00
        // check if l3_enc=0
        let mut j: i32 = 0;
        for sfb in 0..gi.granule.sfbmax {
            let width = gi.granule.width[sfb as usize];
            debug_assert!(width >= 0);
            let mut l = j;
            j += width;
            while l < j {
                if gi.quant.l3_enc[l as usize] != 0 {
                    break;
                }
                l += 1;
            }
            if l == j {
                gi.quant.scalefac[sfb as usize] = SCALEFAC_ANY;
                recalc = 1;
            }
        }

        if gi.quant.scalefac_scale == 0 && gi.quant.preflag == 0 {
            let mut s: i32 = 0;
            for sfb in 0..gi.granule.sfbmax {
                if gi.quant.scalefac[sfb as usize] > 0 {
                    s |= gi.quant.scalefac[sfb as usize];
                }
            }

            if s & 1 == 0 && s != 0 {
                for sfb in 0..gi.granule.sfbmax {
                    if gi.quant.scalefac[sfb as usize] > 0 {
                        gi.quant.scalefac[sfb as usize] >>= 1;
                    }
                }

                gi.quant.scalefac_scale = 1;
                recalc = 1;
            }
        }

        if gi.quant.preflag == 0 && gi.granule.block_type != SHORT_TYPE && cfg.mode_gr == 2 {
            let mut sfb: i32 = 11;
            while sfb < SBPSY_l as i32 {
                if gi.quant.scalefac[sfb as usize] < pretab[sfb as usize]
                    && gi.quant.scalefac[sfb as usize] != SCALEFAC_ANY
                {
                    break;
                }
                sfb += 1;
            }
            if sfb == SBPSY_l as i32 {
                let mut sfb: i32 = 11;
                while sfb < SBPSY_l as i32 {
                    if gi.quant.scalefac[sfb as usize] > 0 {
                        gi.quant.scalefac[sfb as usize] -= pretab[sfb as usize];
                    }
                    sfb += 1;
                }

                gi.quant.preflag = 1;
                recalc = 1;
            }
        }
    }

    l3_side.scfsi[ch].fill(0);

    if cfg.mode_gr == 2
        && gr == 1
        && l3_side.tt[0][ch].granule.block_type != SHORT_TYPE
        && l3_side.tt[1][ch].granule.block_type != SHORT_TYPE
    {
        scfsi_calc(ch as i32, l3_side);
        recalc = 0;
    }
    {
        let gi = &mut l3_side.tt[gr][ch];
        for sfb in 0..gi.granule.sfbmax {
            if gi.quant.scalefac[sfb as usize] == SCALEFAC_ANY {
                gi.quant.scalefac[sfb as usize] = 0;
            }
        }
        if recalc != 0 {
            let _ = scale_bitcount(gfc, gi);
        }
    }
}

/// Port of `all_scalefactors_not_negative` (takehiro.c, `#ifndef
/// NDEBUG` only; kept compiled in release because `debug_assert!`
/// still name-resolves its argument there).
#[cfg_attr(not(debug_assertions), allow(dead_code))]
fn all_scalefactors_not_negative(scalefac: &[i32], n: i32) -> bool {
    for i in 0..n {
        if scalefac[i as usize] < 0 {
            return false;
        }
    }
    true
}

/// Port of `scale_short` (takehiro.c):
/// `18*slen1_tab[i] + 18*slen2_tab[i]`.
#[allow(non_upper_case_globals)]
const scale_short: [i32; 16] = [
    0, 18, 36, 54, 54, 36, 54, 72, 54, 72, 90, 72, 90, 108, 108, 126,
];

/// Port of `scale_mixed` (takehiro.c):
/// `17*slen1_tab[i] + 18*slen2_tab[i]`.
#[allow(non_upper_case_globals)]
const scale_mixed: [i32; 16] = [
    0, 18, 36, 54, 51, 35, 53, 71, 52, 70, 88, 69, 87, 105, 104, 122,
];

/// Port of `scale_long` (takehiro.c):
/// `11*slen1_tab[i] + 10*slen2_tab[i]`.
#[allow(non_upper_case_globals)]
const scale_long: [i32; 16] = [
    0, 10, 20, 30, 33, 21, 31, 41, 32, 42, 52, 43, 53, 63, 64, 74,
];

/// Port of `mpeg1_scale_bitcount` (takehiro.c): also calculates
/// the number of bits necessary to code the scalefactors.
/// Returns nonzero when no scalefac_compress can hold them.
fn mpeg1_scale_bitcount(_gfc: &LameInternalFlags, cod_info: &mut GrInfo) -> i32 {
    let mut max_slen1: i32 = 0;
    let mut max_slen2: i32 = 0;

    debug_assert!(all_scalefactors_not_negative(
        &cod_info.quant.scalefac,
        cod_info.granule.sfbmax
    ));

    let mut tab: &[i32; 16];
    if cod_info.granule.block_type == SHORT_TYPE {
        tab = &scale_short;
        if cod_info.granule.mixed_block_flag != 0 {
            tab = &scale_mixed;
        }
    } else {
        // block_type == 1, 2, or 3 (and NORM_TYPE)
        tab = &scale_long;
        if cod_info.quant.preflag == 0 {
            let mut sfb: i32 = 11;
            while sfb < SBPSY_l as i32 {
                if cod_info.quant.scalefac[sfb as usize] < pretab[sfb as usize] {
                    break;
                }
                sfb += 1;
            }

            if sfb == SBPSY_l as i32 {
                cod_info.quant.preflag = 1;
                let mut sfb: i32 = 11;
                while sfb < SBPSY_l as i32 {
                    cod_info.quant.scalefac[sfb as usize] -= pretab[sfb as usize];
                    sfb += 1;
                }
            }
        }
    }

    let mut sfb: i32 = 0;
    while sfb < cod_info.granule.sfbdivide {
        if max_slen1 < cod_info.quant.scalefac[sfb as usize] {
            max_slen1 = cod_info.quant.scalefac[sfb as usize];
        }
        sfb += 1;
    }

    while sfb < cod_info.granule.sfbmax {
        if max_slen2 < cod_info.quant.scalefac[sfb as usize] {
            max_slen2 = cod_info.quant.scalefac[sfb as usize];
        }
        sfb += 1;
    }

    // from Takehiro TOMINAGA <tominaga@isoternet.org> 10/99:
    // loop over *all* posible values of scalefac_compress to find
    // the one which uses the smallest number of bits. ISO would
    // stop at first valid index
    cod_info.quant.part2_length = LARGE_BITS;
    for k in 0..16usize {
        if max_slen1 < slen1_n[k] && max_slen2 < slen2_n[k] && cod_info.quant.part2_length > tab[k]
        {
            cod_info.quant.part2_length = tab[k];
            cod_info.quant.scalefac_compress = k as i32;
        }
    }
    i32::from(cod_info.quant.part2_length == LARGE_BITS)
}

/// Port of `max_range_sfac_tab` (takehiro.c): table of largest
/// scalefactor values for MPEG2.
#[allow(non_upper_case_globals)]
const max_range_sfac_tab: [[i32; 4]; 6] = [
    [15, 15, 7, 7],
    [15, 15, 7, 0],
    [7, 3, 0, 0],
    [15, 31, 31, 0],
    [7, 7, 7, 0],
    [3, 3, 0, 0],
];

/// Port of `mpeg2_scale_bitcount` (takehiro.c): also counts the
/// number of bits to encode the scalefacs but for MPEG 2 lower
/// sampling frequencies (24, 22.05 and 16 kHz). This is
/// reverse-engineered from section 2.4.3.2 of the MPEG2 IS,
/// "Audio Decoding Layer III". Returns the number of partitions
/// whose scalefactors exceed the table range.
fn mpeg2_scale_bitcount(gfc: &LameInternalFlags, cod_info: &mut GrInfo) -> i32 {
    let mut max_sfac = [0i32; 4];
    let scalefac = cod_info.quant.scalefac;

    // Set partition table. Note that should try to use table one,
    // but do not yet...
    let table_number: usize = if cod_info.quant.preflag != 0 { 2 } else { 0 };

    let row_in_table: usize;
    let partition_table: &'static [i32; 4];
    if cod_info.granule.block_type == SHORT_TYPE {
        row_in_table = 1;
        partition_table = &nr_of_sfb_block[table_number][row_in_table];
        let mut sfb: i32 = 0;
        for partition in 0..4 {
            let nr_sfb = partition_table[partition] / 3;
            for _ in 0..nr_sfb {
                for window in 0..3 {
                    if scalefac[(sfb * 3 + window) as usize] > max_sfac[partition] {
                        max_sfac[partition] = scalefac[(sfb * 3 + window) as usize];
                    }
                }
                sfb += 1;
            }
        }
    } else {
        row_in_table = 0;
        partition_table = &nr_of_sfb_block[table_number][row_in_table];
        let mut sfb: i32 = 0;
        for partition in 0..4 {
            let nr_sfb = partition_table[partition];
            for _ in 0..nr_sfb {
                if scalefac[sfb as usize] > max_sfac[partition] {
                    max_sfac[partition] = scalefac[sfb as usize];
                }
                sfb += 1;
            }
        }
    }

    let mut over: i32 = 0;
    for partition in 0..4 {
        if max_sfac[partition] > max_range_sfac_tab[table_number][partition] {
            over += 1;
        }
    }
    if over == 0 {
        // Since no bands have been over-amplified, we can set
        // scalefac_compress and slen[] for the formatter
        #[allow(non_upper_case_globals)]
        const log2tab: [i32; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];

        cod_info.quant.sfb_partition_table = Some(partition_table);
        for partition in 0..4 {
            cod_info.quant.slen[partition] = log2tab[max_sfac[partition] as usize];
        }

        // set scalefac_compress
        let slen1 = cod_info.quant.slen[0];
        let slen2 = cod_info.quant.slen[1];
        let slen3 = cod_info.quant.slen[2];
        let slen4 = cod_info.quant.slen[3];

        match table_number {
            0 => {
                cod_info.quant.scalefac_compress =
                    (((slen1 * 5) + slen2) << 4) + (slen3 << 2) + slen4;
            }
            1 => {
                cod_info.quant.scalefac_compress = 400 + (((slen1 * 5) + slen2) << 2) + slen3;
            }
            2 => {
                cod_info.quant.scalefac_compress = 500 + (slen1 * 3) + slen2;
            }
            _ => {
                lame_errorf(Some(gfc), "intensity stereo not implemented yet\n");
            }
        }
    }
    if over == 0 {
        debug_assert!(cod_info.quant.sfb_partition_table.is_some());
        cod_info.quant.part2_length = 0;
        for partition in 0..4 {
            cod_info.quant.part2_length +=
                cod_info.quant.slen[partition] * partition_table[partition];
        }
    }
    over
}

/// Port of `scale_bitcount` (takehiro.c): dispatch on MPEG
/// version (`mode_gr` 2 is MPEG-1).
pub fn scale_bitcount(gfc: &LameInternalFlags, cod_info: &mut GrInfo) -> i32 {
    if gfc.cfg.mode_gr == 2 {
        mpeg1_scale_bitcount(gfc, cod_info)
    } else {
        mpeg2_scale_bitcount(gfc, cod_info)
    }
}

/// Port of `huffman_init` (takehiro.c): install the choose_table
/// routine (scalar only here, see module docs) and precompute
/// `bv_scf`, the region subdivision for every big-values size.
pub fn huffman_init(gfc: &mut LameInternalFlags) {
    // Ascending in C, so the widest implementation the machine
    // offers is the one left standing; here only the scalar
    // routine exists.
    gfc.choose_table = Some(choose_table_c);

    let mut i: i32 = 2;
    while i <= SAMPLES_PER_GRANULE as i32 {
        let mut scfb_anz: i32 = 0;
        loop {
            scfb_anz += 1;
            if gfc.scalefac_band.l[scfb_anz as usize] >= i {
                break;
            }
        }

        let mut bv_index = subdv_table[scfb_anz as usize].region0_count;
        while gfc.scalefac_band.l[(bv_index + 1) as usize] > i {
            bv_index -= 1;
        }

        if bv_index < 0 {
            // this is an indication that everything is going to
            // be encoded as region0: bigvalues < region0 <
            // region1, so lets set region0, region1 to some
            // value larger than bigvalues
            bv_index = subdv_table[scfb_anz as usize].region0_count;
        }

        gfc.sv_qnt.bv_scf[(i - 2) as usize] = bv_index as u8;

        let mut bv_index = subdv_table[scfb_anz as usize].region1_count;
        while gfc.scalefac_band.l
            [(bv_index + gfc.sv_qnt.bv_scf[(i - 2) as usize] as i32 + 2) as usize]
            > i
        {
            bv_index -= 1;
        }

        if bv_index < 0 {
            bv_index = subdv_table[scfb_anz as usize].region1_count;
        }

        gfc.sv_qnt.bv_scf[(i - 1) as usize] = bv_index as u8;
        i += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subdv_table_shape() {
        assert_eq!(subdv_table.len(), 23);
        assert_eq!(subdv_table[0].region0_count, 0);
        assert_eq!(subdv_table[22].region0_count, 6);
        assert_eq!(subdv_table[22].region1_count, 7);
        // region counts never shrink as bands are added, and stay
        // inside the REGION0/1_COUNT_LIMIT search bounds
        for w in subdv_table.windows(2) {
            assert!(w[1].region0_count >= w[0].region0_count);
            assert!(w[1].region1_count >= w[0].region1_count);
        }
        for e in subdv_table {
            assert!(e.region0_count < REGION0_COUNT_LIMIT);
            assert!(e.region1_count < REGION1_COUNT_LIMIT);
        }
    }

    #[test]
    fn slen_tables_match_scale_tables() {
        // the C comments give the formulas; check every entry
        for k in 0..16 {
            assert_eq!(scale_short[k], 18 * slen1_tab[k] + 18 * slen2_tab[k]);
            assert_eq!(scale_mixed[k], 17 * slen1_tab[k] + 18 * slen2_tab[k]);
            assert_eq!(scale_long[k], 11 * slen1_tab[k] + 10 * slen2_tab[k]);
            // slen*_n is 2^slen*_tab, the value limit per group
            assert_eq!(slen1_n[k], 1 << slen1_tab[k]);
            assert_eq!(slen2_n[k], 1 << slen2_tab[k]);
        }
    }

    #[test]
    fn huf_tbl_noesc_candidates() {
        assert_eq!(huf_tbl_noESC.len(), 15);
        for w in huf_tbl_noESC.windows(2) {
            assert!(w[1] >= w[0]);
        }
        // from2/from3 read ht[t1] (and t1+1, t1+2 for from3);
        // all must be real tables whose xlen covers the maximum
        for (idx, &t1) in huf_tbl_noESC.iter().enumerate() {
            let max = idx as u32 + 1;
            assert!(t1 >= 1 && (t1 as usize) < HTN);
            if max >= 4 {
                assert!((t1 as usize) + 2 < HTN);
            }
            assert!(ht[t1 as usize].xlen > max || max <= 3);
        }
    }

    #[test]
    fn ix_max_pairs() {
        assert_eq!(ix_max(&[0, 0]), 0);
        assert_eq!(ix_max(&[3, 9, 7, 1]), 9);
        assert_eq!(ix_max(&[5, 2, 4, 4, 0, 6]), 6);
    }

    #[test]
    fn quantize_lines_xrpow_01_threshold() {
        // compareval0 = (1 - 0.4054) / 1 = 0.5946
        let xr = [0.0f32, 0.59, 0.60, 1.0];
        let mut ix = [9i32; 4];
        quantize_lines_xrpow_01(1.0, &xr, &mut ix);
        assert_eq!(ix, [0, 0, 1, 1]);
    }

    #[test]
    fn quantize_lines_xrpow_known_values() {
        // istep 1: ix = trunc(xr + adj43[trunc(xr)]); adj43[0] is
        // ~0.4054 so 0 stays 0, and 8.0 lands back on 8 (the
        // 4/3-power rounding the table encodes)
        let xr = [0.0f32, 0.4, 1.0, 8.0];
        let mut ix = [9i32; 4];
        quantize_lines_xrpow(1.0, &xr, &mut ix);
        assert_eq!(ix[0], 0);
        assert_eq!(ix[3], 8);
        // monotone non-decreasing in xr
        let xr: Vec<FLOAT> = (0..64).map(|i| i as FLOAT * 0.25).collect();
        let mut ix = vec![0i32; 64];
        quantize_lines_xrpow(1.0, &xr, &mut ix);
        for w in ix.windows(2) {
            assert!(w[1] >= w[0]);
        }
    }

    #[test]
    fn choose_table_zero_region() {
        let mut bits = 7;
        assert_eq!(choose_table_c(&[0, 0, 0, 0], &mut bits), 0);
        assert_eq!(bits, 7);
    }

    #[test]
    fn choose_table_ones() {
        // max 1 -> table 1; each pair (1,1) costs ht[1].hlen[3]
        let ix = [1i32; 8];
        let mut bits = 0;
        assert_eq!(choose_table_c(&ix, &mut bits), 1);
        assert_eq!(bits, 4 * ht[1].hlen[3] as i32);
    }

    #[test]
    fn choose_table_from3_picks_cheapest() {
        // max 5 -> candidates 7, 8, 9; expected bits recomputed
        // straight from the hlen tables
        let ix = [5i32, 0, 3, 5, 1, 2, 5, 5];
        let mut expected = i32::MAX;
        let mut expected_t = 0;
        for (t, tab) in ht.iter().enumerate().take(10).skip(7) {
            let xlen = ht[7].xlen as usize;
            let mut sum = 0i32;
            for pair in ix.chunks_exact(2) {
                sum += tab.hlen[pair[0] as usize * xlen + pair[1] as usize] as i32;
            }
            if sum < expected {
                expected = sum;
                expected_t = t as i32;
            }
        }
        let mut bits = 0;
        assert_eq!(choose_table_c(&ix, &mut bits), expected_t);
        assert_eq!(bits, expected);
    }

    #[test]
    fn choose_table_esc_and_too_big() {
        // max 100 -> linbits tables (16..32), positive bit count
        let ix = [100i32, 0, 0, 0];
        let mut bits = 0;
        let t = choose_table_c(&ix, &mut bits);
        assert!((16..32).contains(&t), "table {t}");
        assert!(bits > 0);
        // above IXMAX_VAL -> reject with LARGE_BITS
        let ix = [IXMAX_VAL + 1, 0];
        let mut bits = 0;
        assert_eq!(choose_table_c(&ix, &mut bits), -1);
        assert_eq!(bits, LARGE_BITS);
    }

    #[test]
    fn huffman_init_bv_scf() {
        let mut gfc = LameInternalFlags::default();
        // sfBandIndex 44.1 kHz long bands (quantize_pvt.c)
        gfc.scalefac_band.l = [
            0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342,
            418, 576,
        ];
        huffman_init(&mut gfc);
        assert!(gfc.choose_table.is_some());
        // region counts stay within the search limits everywhere
        for i in (2..=SAMPLES_PER_GRANULE).step_by(2) {
            assert!((gfc.sv_qnt.bv_scf[i - 2] as i32) < REGION0_COUNT_LIMIT);
            assert!((gfc.sv_qnt.bv_scf[i - 1] as i32) < REGION1_COUNT_LIMIT);
        }
        // full granule: 22 bands -> subdv (6, 7), both fit
        assert_eq!(gfc.sv_qnt.bv_scf[SAMPLES_PER_GRANULE - 2], 6);
        assert_eq!(gfc.sv_qnt.bv_scf[SAMPLES_PER_GRANULE - 1], 7);
    }

    #[test]
    fn scale_bitcount_mpeg1_long() {
        let mut gfc = LameInternalFlags::default();
        gfc.cfg.mode_gr = 2;
        let mut gi = GrInfo::default();
        gi.granule.sfbmax = SBPSY_l as i32;
        gi.granule.sfbdivide = 11;
        // all-zero scalefactors: compress 0, no part2 bits
        assert_eq!(scale_bitcount(&gfc, &mut gi), 0);
        assert_eq!(gi.quant.scalefac_compress, 0);
        assert_eq!(gi.quant.part2_length, 0);
        // scalefactors 7 everywhere (preflag set so pretab is not
        // subtracted): cheapest holder is k=13 (slen 3+3, 63 bits)
        gi.quant.preflag = 1;
        for sf in gi.quant.scalefac.iter_mut().take(SBPSY_l) {
            *sf = 7;
        }
        assert_eq!(scale_bitcount(&gfc, &mut gi), 0);
        assert_eq!(gi.quant.scalefac_compress, 13);
        assert_eq!(gi.quant.part2_length, 63);
    }

    #[test]
    fn noquant_count_bits_empty_and_small() {
        let gfc = LameInternalFlags::default();
        let mut gi = GrInfo::default();
        gi.granule.block_type = SHORT_TYPE;
        gi.granule.max_nonzero_coeff = 0;
        assert_eq!(noquant_count_bits(&gfc, &mut gi, None), 0);
        assert_eq!(gi.huffman.big_values, 0);
        assert_eq!(gi.huffman.count1, 0);

        gi.quant.l3_enc[0] = 5;
        gi.quant.l3_enc[1] = 3;
        gi.granule.max_nonzero_coeff = 1;
        let bits = noquant_count_bits(&gfc, &mut gi, None);
        assert_eq!(gi.huffman.big_values, 2);
        assert_eq!(gi.huffman.count1, 2);
        assert!(bits > 0);
        // max 5 -> one of tables 7, 8, 9 in region 1 (short block
        // with zero scalefac_band.s puts everything there)
        assert!((7..=9).contains(&gi.huffman.table_select[1]));
    }
}
