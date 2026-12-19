//! Port of flame_quant.h:8571-9780: `fq_realize` (write a chosen
//! quantization into the granule), the pair/table helpers
//! `fq_pair_bits`/`fq_tbl_max`, the exact lower-bound prune
//! `fq_eff_prune_skip`, and the post-realize true-Huffman RDOQ
//! `fq_rdoq_ex`/`fq_rdoq` (Pass 1 within-region pairs, Pass 2
//! count1 quadruples + joint subset drop, Pass 2b c1_fill
//! quad-completion, Pass 3 count1->rzero tail trim, Pass 5
//! rzero->count1 HF air rescue; Pass 4 lives in the frame solver).
//! Every pass is gated on exact J = D + lambda*bits + lpks*pen and
//! the final gate restores the original `ix` unless J improves.
//!
//! Transcription notes:
//! - NEON variants are skipped: the `FQ_NEON` zeroing loops in
//!   `fq_realize`, the `vabsq_f32` fills of `ax_arr`, and the
//!   `FQ_NEON && FQ_A64` `vmaxvq_f32` threshold test in Pass 2.
//!   The scalar forms compute identical values (zero / fabsf /
//!   four scalar compares). No SSE variant exists in this range.
//! - C nullable pointers become `Option<&mut _>` (`hc_out`,
//!   `lo_out`, `bc_out`, `hc_ok_out`, `orig_D_out`, `dpen_out`);
//!   `D_out` is a plain `&mut f32` (never NULL in C callers).
//!   `hc_p` is `hc_out` when present, else a local cache, as in C.
//! - `gi->granule.xr` is copied to a local array so `ix`
//!   (`gi.quant.l3_enc`) can be mutated while reading `xr`; values
//!   are identical. `fq_quant_variant` writes into a scratch band
//!   buffer that is then copied into `ix` (it only reads
//!   `gi.granule.width`/`xr` and writes the band), avoiding the
//!   C aliasing of `gi` and `ix + st_b`.
//! - C uninitialized stack arrays are zero-initialized; entries C
//!   leaves unset (e.g. `step`/`istep` of zeroed rzero-tail bands)
//!   are never read for a decision (their `b_of` is -1), so the
//!   zero fill cannot change results.
//! - Sibling-chunk helpers are referenced by their C names:
//!   `build::fq_quant_variant`, `huff::fq_huff_final`,
//!   `huff::fq_huff_bits_cached`, `huff::fq_huff_bits_cached_lim`
//!   (all present with the signatures used here).

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use super::build::fq_quant_variant;
use super::huff::{
    fq_hcache_init, fq_hcache_update_band, fq_huff_bits, fq_huff_bits_cached,
    fq_huff_bits_cached_lim, fq_huff_final, fq_max_i32,
};
use super::nn::{fq_eff_noise_m, fq_nn_mus_w};
use super::quant::{fq_dist_fast, fq_hole_pen_fast, fq_noise_band_ax_mx, fq_quant_air_c1};
use super::search::{
    fq_cap1, fq_cap2, fq_scale_long, fq_scale_mixed, fq_scale_short, fq_slen1, fq_slen2,
};
use super::{fq_tables, FqBandCache, FqChoice, FqHcache, FqHlayout, FqUnit, FQ_BIG, FQ_SOFF};
use crate::quantize_pvt::{pow43, pretab};
use crate::tables::{ht, t32l, t33l};
use crate::takehiro::scale_bitcount;
use crate::types::{
    FlameParams, GrInfo, LameInternalFlags, Max, Min, SBMAX_l, FLOAT, LARGE_BITS, NORM_TYPE,
    SAMPLES_PER_GRANULE, SFBMAX,
};

/// Port of `fq_realize()` (flame_quant.h:8577-8663): writes the
/// choice into the granule and returns its real size in bits. For
/// long blocks the Huffman details are left out (see
/// `fq_huff_bits`); the frame that is kept gets them from
/// `fq_huff_final()`. Returns `LARGE_BITS` when
/// `scale_bitcount` rejects the scalefactors.
pub fn fq_realize(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    gi: &mut GrInfo,
    u: &FqUnit,
    c: &FqChoice,
    xrpow: &[FLOAT],
    will_rdoq: i32,
) -> i32 {
    let cfg = &gfc.cfg;
    gi.quant.global_gain = c.g;
    gi.quant.scalefac_scale = c.scale;
    gi.quant.preflag = c.pre;
    gi.quant.subblock_gain[0] = c.sbg[0];
    gi.quant.subblock_gain[1] = c.sbg[1];
    gi.quant.subblock_gain[2] = c.sbg[2];
    gi.quant.subblock_gain[3] = 0;
    if u.nsf < SFBMAX as i32 {
        for v in &mut gi.quant.scalefac[u.nsf as usize..] {
            *v = 0;
        }
    }
    for b in 0..u.nb {
        let st_b = u.start[b as usize];
        let w_b = u.start[(b + 1) as usize] - st_b;
        if b < u.nsf {
            gi.quant.scalefac[b as usize] = c.sf[b as usize];
        }
        if c.k[b as usize] > 0 {
            // Scratch band buffer, copied into ix (see module docs).
            let mut band = [0i32; SAMPLES_PER_GRANULE];
            let r = fq_quant_variant(
                fp,
                u,
                gi,
                xrpow,
                b,
                u.szero[b as usize] - c.k[b as usize],
                c.v[b as usize],
                &mut band,
            );
            if r < 0 {
                for v in &mut gi.quant.l3_enc[st_b as usize..(st_b + w_b) as usize] {
                    *v = 0;
                }
            } else {
                let n = gi.granule.width[b as usize];
                gi.quant.l3_enc[st_b as usize..(st_b + n) as usize]
                    .copy_from_slice(&band[..n as usize]);
            }
        } else {
            for v in &mut gi.quant.l3_enc[st_b as usize..(st_b + w_b) as usize] {
                *v = 0;
            }
        }
    }
    if u.start[u.nb as usize] < SAMPLES_PER_GRANULE as i32 {
        let st_t = u.start[u.nb as usize];
        for v in &mut gi.quant.l3_enc[st_t as usize..] {
            *v = 0;
        }
    }
    if c.share != 0 || fp.scfsi != 0 {
        let sh = c.share;
        let n1 = (if sh & 1 != 0 { 0 } else { 6 }) + (if sh & 2 != 0 { 0 } else { 5 });
        let n2 = (if sh & 4 != 0 { 0 } else { 5 }) + (if sh & 8 != 0 { 0 } else { 5 });
        let mut s1 = 0;
        let mut s2 = 0;
        // the shortest lengths that hold the scalefactors that are
        // sent, without silently mutating preflag/scalefac behind
        // scfsi's back
        if u.is_short == 0 {
            for b in 0..u.nsf {
                let cls = if b < 6 {
                    0
                } else if b < 11 {
                    1
                } else if b < 16 {
                    2
                } else {
                    3
                };
                if (sh >> cls) & 1 == 0 {
                    if b < 11 {
                        s1 = Max(s1, c.sf[b as usize]);
                    } else {
                        s2 = Max(s2, c.sf[b as usize]);
                    }
                }
            }
            gi.quant.scalefac_compress = c.comp;
            gi.quant.part2_length = fq_slen1[c.comp as usize] * n1 + fq_slen2[c.comp as usize] * n2;
            for i in 0..16 {
                if s1 <= fq_cap1[fq_slen1[i as usize] as usize]
                    && s2 <= fq_cap2[fq_slen2[i as usize] as usize]
                    && fq_slen1[i as usize] * n1 + fq_slen2[i as usize] * n2 < gi.quant.part2_length
                {
                    gi.quant.scalefac_compress = i;
                    gi.quant.part2_length = fq_slen1[i as usize] * n1 + fq_slen2[i as usize] * n2;
                }
            }
        } else if scale_bitcount(gfc, gi) != 0 {
            return LARGE_BITS;
        }
    } else if scale_bitcount(gfc, gi) != 0 {
        return LARGE_BITS;
    }
    if will_rdoq != 0 && u.is_short == 0 {
        // fq_rdoq will run fq_huff_bits_ex immediately; skip
        // redundant count here
        return gi.quant.part2_length;
    }
    if cfg.use_best_huffman == 1 && gi.granule.block_type == NORM_TYPE {
        let bits = fq_huff_bits(gfc, gi);
        return bits + gi.quant.part2_length;
    }
    fq_huff_final(gfc, gi);
    gi.huffman.part2_3_length + gi.quant.part2_length
}

/// Port of `fq_pair_bits()` (flame_quant.h:8665-8680): exact
/// Huffman bits of the value pair `(x, y)` under table `tbl`
/// (0 = no table, 16+ = escape tables with linbits per escape).
pub fn fq_pair_bits(tbl: i32, x: i32, y: i32) -> i32 {
    if tbl == 0 {
        return 0;
    }
    if tbl < 16 {
        let xlen = ht[tbl as usize].xlen as i32;
        ht[tbl as usize].hlen[(x * xlen + y) as usize] as i32
    } else {
        let linbits = ht[tbl as usize].xlen as i32;
        let xc = if x >= 15 { 15 } else { x };
        let yc = if y >= 15 { 15 } else { y };
        ht[tbl as usize].hlen[(xc * 16 + yc) as usize] as i32
            + ((x >= 15) as i32 + (y >= 15) as i32) * linbits
    }
}

/// Port of `fq_tbl_max()` (flame_quant.h:8682-8693): largest
/// value table `tbl` can code (escape tables capped at 8191).
pub fn fq_tbl_max(tbl: i32) -> i32 {
    if tbl == 0 {
        return 0;
    }
    if tbl < 16 {
        return ht[tbl as usize].xlen as i32 - 1;
    }
    let m = 15 + ht[tbl as usize].linmax as i32;
    if m > 8191 {
        8191
    } else {
        m
    }
}

/// Port of `fq_eff_prune_skip()` (flame_quant.h:8708-8747):
/// exact convex/concave/piecewise lower-bound prune for a
/// single-band effective-noise step. Returns 1 iff
/// `dD + lpks*dP + lambda*db >= best_dJ` is mathematically
/// guaranteed (`p_lb` is the `lpks*dP` lower bound).
pub fn fq_eff_prune_skip(
    pl_b: f32,
    ph_b: f32,
    xm: f32,
    n_cur: f32,
    inv_n_cur: f32,
    en_new: f32,
    d_cur: f32,
    p_lb: f32,
    lambda: f32,
    db: i32,
    best_dj: f32,
) -> i32 {
    let dn_e = en_new - n_cur;
    if pl_b > 0.0 && pl_b <= 1.0 && ph_b >= 1.0 {
        if n_cur <= xm && en_new <= xm {
            if dn_e > 0.0 {
                let need = best_dj - lambda * db as f32 - p_lb;
                if need <= 0.0
                    || 0.998f32 * d_cur * pl_b * dn_e >= need * (n_cur + (1.0f32 - pl_b) * dn_e)
                {
                    return 1;
                }
            } else if dn_e < 0.0
                && 1.002f32 * d_cur * dn_e + (lambda * db as f32 + p_lb - best_dj) * n_cur >= 0.0
            {
                return 1;
            }
        } else if n_cur >= xm && en_new >= xm {
            let lb_dd =
                (ph_b * d_cur * inv_n_cur) * dn_e * if dn_e > 0.0 { 0.995f32 } else { 1.005f32 };
            if lb_dd + p_lb + lambda * db as f32 >= best_dj {
                return 1;
            }
        }
    } else if pl_b > 0.0 && pl_b <= 1.0 && (ph_b <= 0.0 || (ph_b >= pl_b && ph_b <= 1.0)) {
        if dn_e > 0.0 {
            let need = best_dj - lambda * db as f32 - p_lb;
            let pe = if ph_b > 0.0 && n_cur > xm { ph_b } else { pl_b };
            if need <= 0.0 || 0.998f32 * d_cur * pe * dn_e >= need * (n_cur + (1.0f32 - pe) * dn_e)
            {
                return 1;
            }
        } else if dn_e < 0.0
            && 1.002f32 * d_cur * dn_e + (lambda * db as f32 + p_lb - best_dj) * n_cur >= 0.0
        {
            return 1;
        }
    } else if pl_b >= 1.0 && (ph_b <= 0.0 || ph_b >= pl_b) {
        let pe_cv = if ph_b > 0.0 && n_cur > xm { ph_b } else { pl_b };
        let lb_dd =
            (pe_cv * d_cur * inv_n_cur) * dn_e * if dn_e > 0.0 { 0.995f32 } else { 1.005f32 };
        if lb_dd + p_lb + lambda * db as f32 >= best_dj {
            return 1;
        }
    }
    0
}

/// Port of `fq_rdoq_ex()` (flame_quant.h:8749-9765):
/// post-realize true-Huffman RDOQ (line-level soft-decision
/// quantization): refines individual quantized coefficients
/// `ix[i]` against exact Huffman pair/quadruple bit costs and
/// exact backward count1->rzero tail trimming. Always gated on
/// exact J. (Pass 4, which clamps values to the ceiling of a
/// region's table class and pulls big values into count1, is
/// run by `fq_frame_solve()` on the frame it settles on.)
/// Returns total bits (part2 + part2_3); `*d_out` is the final
/// distortion. `hc_in_valid`/`orig_huff_in` let the caller hand
/// in a cached layout (`lo_out`/`hc_out` prefilled).
#[allow(non_snake_case)]
pub fn fq_rdoq_ex(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    gi: &mut GrInfo,
    u: &FqUnit,
    c: &FqChoice,
    xrpow: &[FLOAT],
    lambda: f32,
    ks: f32,
    D_out: &mut f32,
    hc_out: Option<&mut FqHcache>,
    mut lo_out: Option<&mut FqHlayout>,
    mut bc_out: Option<&mut FqBandCache>,
    mut hc_ok_out: Option<&mut i32>,
    hc_in_valid: i32,
    orig_huff_in: i32,
    mut orig_D_out: Option<&mut f32>,
    mut dpen_out: Option<&mut f32>,
) -> i32 {
    let cfg = &gfc.cfg;
    let xr = gi.granule.xr;
    let mut orig_ix = [0i32; SAMPLES_PER_GRANULE];
    let mut b_of = [0i32; SAMPLES_PER_GRANULE];
    let mut ax_arr = [0.0f32; SAMPLES_PER_GRANULE];
    let mut step = [0.0f32; SFBMAX];
    let mut istep = [0.0f32; SFBMAX];
    let mut noise = [0.0f32; SFBMAX];
    let mut eq = [0.0f32; SFBMAX];
    let mut dist = [0.0f32; SFBMAX];
    let mut pen = [0.0f32; SFBMAX];
    let mut eff_n = [0.0f32; SFBMAX];
    let mut eff_inv_n = [0.0f32; SFBMAX];
    let mut raw_dist = [0.0f32; SFBMAX];
    let mut raw_slope = [0.0f32; SFBMAX];
    let mut has_pen = [0u8; SFBMAX];
    let mut raw_ok = [0u8; SFBMAX];
    let mut eff_dist_ok = [0u8; SFBMAX];
    let lam_pen = if u.hcap_u > 0.0 && lambda > u.hcap_u {
        u.hcap_u
    } else {
        lambda
    };
    let lpks = lam_pen * ks;
    let p_base = u.p_lo_u;
    let p_hi_u = u.p_hi_u;
    let hole_p = fp.hole_p;
    let h_scale = u.hole_scale;
    let h_floor = u.hole_floor;
    let cv_u = p_base >= 1.0 && (p_hi_u <= 0.0 || p_hi_u >= p_base);
    let cc_u =
        p_base > 0.0 && p_base <= 1.0 && (p_hi_u <= 0.0 || (p_hi_u >= p_base && p_hi_u <= 1.0));
    let pw_u = !cv_u && !cc_u && p_base > 0.0 && p_base <= 1.0 && p_hi_u >= 1.0;
    let mut tot_D = 0.0f32;
    let mut tot_pen = 0.0f32;
    let mut have_final_huff = 0;
    let cached_final_huff = 0;
    let mut any_chg = 0;
    let mut have_hc = 0;
    let mut dirty_b: u32 = 0;
    let mut hc_local = FqHcache::default();
    let has_hc_out = hc_out.is_some();
    let has_lo_out = lo_out.is_some();
    let hc_p: &mut FqHcache = match hc_out {
        Some(h) => h,
        None => &mut hc_local,
    };
    let mut orig_lo = FqHlayout::default();
    let sfb_l = &gfc.scalefac_band.l;
    let mult = 2 << c.scale;
    let t = fq_tables();
    let pow43_t = &*pow43;

    if let Some(v) = &mut hc_ok_out {
        **v = 0;
    }
    if let Some(bc) = &mut bc_out {
        bc.valid_mask = 0;
    }
    if let Some(v) = &mut orig_D_out {
        **v = c.D;
    }
    if let Some(v) = &mut dpen_out {
        **v = 0.0;
    }

    if u.is_short != 0 && fp.short_rdoq == 0 {
        // Keep fast and safe on long/start/stop blocks (~97% of
        // frames)
        *D_out = c.D;
        return gi.huffman.part2_3_length + gi.quant.part2_length;
    }
    if gi.granule.max_nonzero_coeff <= 0
        || c.estbits
            <= if u.is_short != 0 {
                if u.is_mixed != 0 {
                    fq_scale_mixed[c.comp as usize]
                } else {
                    fq_scale_short[c.comp as usize]
                }
            } else {
                fq_scale_long[c.comp as usize]
            }
    {
        // All bands zeroed: nothing for RDOQ to modify
        *D_out = c.D;
        return gi.quant.part2_length;
    }

    // Get exact current Huffman regions and tables FIRST via
    // cached prefix-sum layout, so band setup only touches bands
    // < c1_end and end-of-RDOQ only updates dirty bands!
    let orig_huff;
    let mut bigv;
    let mut c1_end;
    let r0_end;
    let r1_end;
    if cfg.use_best_huffman == 1 && gi.granule.block_type == NORM_TYPE {
        if hc_in_valid != 0 && has_hc_out && has_lo_out {
            if let Some(lo) = lo_out.as_deref() {
                orig_lo = *lo;
            }
            orig_huff = orig_huff_in;
        } else {
            fq_hcache_init(hc_p, &gi.quant.l3_enc, sfb_l);
            orig_huff = fq_huff_bits_cached(gfc, gi, hc_p, Some(&mut orig_lo));
        }
        have_hc = 1;
        bigv = orig_lo.bigv;
        c1_end = orig_lo.c1_end;
        r0_end = orig_lo.r0_end;
        r1_end = orig_lo.r1_end;
        gi.huffman.table_select[0] = orig_lo.tbl[0];
        gi.huffman.table_select[1] = orig_lo.tbl[1];
        gi.huffman.table_select[2] = orig_lo.tbl[2];
        gi.huffman.count1table_select = orig_lo.c1tbl;
    } else {
        fq_huff_final(gfc, gi);
        orig_huff = gi.huffman.part2_3_length;
        bigv = gi.huffman.big_values;
        c1_end = gi.huffman.count1;
        r0_end = if u.is_short != 0 {
            3 * gfc.scalefac_band.s[3]
        } else {
            gfc.scalefac_band.l[8]
        };
        r1_end = SAMPLES_PER_GRANULE as i32;
    }
    if bigv > SAMPLES_PER_GRANULE as i32 {
        bigv = SAMPLES_PER_GRANULE as i32;
    }
    if c1_end > SAMPLES_PER_GRANULE as i32 {
        c1_end = SAMPLES_PER_GRANULE as i32;
    }
    if c1_end <= 0 {
        if have_hc != 0 && hc_ok_out.is_some() {
            if let Some(v) = &mut hc_ok_out {
                **v = 1;
            }
            if let Some(lo) = &mut lo_out {
                **lo = orig_lo;
            }
        }
        *D_out = c.D;
        return orig_huff + gi.quant.part2_length;
    }

    for i in 0..c1_end {
        b_of[i as usize] = -1;
    }
    for b in 0..u.nb {
        let st_b = u.start[b as usize];
        let en_b_idx = u.start[(b + 1) as usize];
        has_pen[b as usize] = if u.kappa_u > 0.0
            && u.n_eff[b as usize] > 0
            && u.en[b as usize] > u.xmin[b as usize]
        {
            1
        } else {
            0
        };
        if st_b >= c1_end && c.k[b as usize] == 0 {
            // Entirely in rzero tail: never modified by Passes
            // 1-3, but Pass 5 reads dist[b] and pen[b] when
            // rescuing zeroed HF bands!
            noise[b as usize] = u.en[b as usize];
            eq[b as usize] = 0.0;
            eff_n[b as usize] = u.en[b as usize];
            eff_inv_n[b as usize] = u.inv_en[b as usize];
            dist[b as usize] = u.dz[b as usize];
            raw_ok[b as usize] = 0;
            eff_dist_ok[b as usize] = 1;
            pen[b as usize] = if has_pen[b as usize] != 0 {
                u.pz[b as usize]
            } else {
                0.0
            };
            tot_D += dist[b as usize];
            tot_pen += pen[b as usize];
            continue;
        }
        let mut s = c.g;
        if u.is_short != 0 && b >= u.nl {
            s -= 8 * c.sbg[((b - u.nl) % 3) as usize];
        }
        if b < u.nsf {
            s -= mult
                * (c.sf[b as usize]
                    + if u.is_short == 0 && c.pre != 0 {
                        pretab[b as usize]
                    } else {
                        0
                    });
        }
        if s < -FQ_SOFF {
            s = -FQ_SOFF;
        }
        if s >= 300 {
            s = 299;
        }
        step[b as usize] = t.fq_step[(s + FQ_SOFF) as usize];
        istep[b as usize] = t.fq_istep[(s + FQ_SOFF) as usize];
        if st_b < c1_end {
            let ie = Min(en_b_idx, c1_end);
            for i in st_b..ie {
                b_of[i as usize] = b;
            }
        }
        if c.k[b as usize] == 0 {
            let ie = Min(en_b_idx, c1_end);
            for i in st_b..ie {
                ax_arr[i as usize] = xr[i as usize].abs();
            }
            noise[b as usize] = u.en[b as usize];
            eq[b as usize] = 0.0;
            eff_n[b as usize] = u.en[b as usize];
            eff_inv_n[b as usize] = u.inv_en[b as usize];
            dist[b as usize] = u.dz[b as usize];
            raw_ok[b as usize] = 0;
            eff_dist_ok[b as usize] = 1;
            pen[b as usize] = if has_pen[b as usize] != 0 {
                u.pz[b as usize]
            } else {
                0.0
            };
            tot_D += dist[b as usize];
            tot_pen += pen[b as usize];
            continue;
        }
        {
            let nb_w = en_b_idx - st_b;
            let mx_b = if have_hc != 0 && b < SBMAX_l as i32 {
                hc_p.bm[b as usize]
            } else {
                99
            };
            for i in st_b..en_b_idx {
                ax_arr[i as usize] = xr[i as usize].abs();
            }
            let mut eq_b = 0.0f32;
            noise[b as usize] = fq_noise_band_ax_mx(
                &ax_arr[st_b as usize..],
                &gi.quant.l3_enc[st_b as usize..],
                nb_w,
                s,
                mx_b,
                &mut eq_b,
            );
            eq[b as usize] = eq_b;
        }
        eff_n[b as usize] = fq_eff_noise_m(
            gfc,
            noise[b as usize],
            eq[b as usize],
            u.en[b as usize],
            u.sqrt_en[b as usize],
            u.env_beta[b as usize],
        );
        eff_inv_n[b as usize] = if eff_n[b as usize] > 0.0 {
            1.0 / eff_n[b as usize]
        } else {
            0.0
        };
        dist[b as usize] = fq_dist_fast(
            u.p_lo_b[b as usize],
            u.p_hi_b[b as usize],
            u.wxa[b as usize],
            eff_n[b as usize],
            u.inv_xmin[b as usize],
        );
        raw_ok[b as usize] = if u.env_beta[b as usize] == 0.0
            && u.p_lo_b[b as usize] == p_base
            && u.p_hi_b[b as usize] == p_hi_u
        {
            1
        } else {
            0
        };
        raw_dist[b as usize] = dist[b as usize];
        if raw_ok[b as usize] != 0 && noise[b as usize] > 0.0 {
            let pe_s = if p_hi_u > 0.0 && noise[b as usize] > u.xmin[b as usize] {
                p_hi_u
            } else {
                p_base
            };
            raw_slope[b as usize] = pe_s * raw_dist[b as usize] / noise[b as usize];
        } else {
            raw_slope[b as usize] = 0.0;
        }
        eff_dist_ok[b as usize] = 1;
        pen[b as usize] = if has_pen[b as usize] != 0 {
            fq_hole_pen_fast(
                u.kn[b as usize],
                hole_p,
                h_scale,
                h_floor,
                eq[b as usize],
                u.en[b as usize],
                u.inv_en[b as usize],
            )
        } else {
            0.0
        };
        tot_D += dist[b as usize];
        tot_pen += pen[b as usize];
    }
    let orig_D = tot_D;
    let orig_pen = tot_pen;
    if let Some(v) = &mut orig_D_out {
        **v = orig_D;
    }
    let orig_J = tot_D + lambda * orig_huff as f32 + lpks * tot_pen;
    let orig_c1_end = c1_end;
    {
        let n = if u.u_air_on != 0 {
            SAMPLES_PER_GRANULE
        } else {
            orig_c1_end as usize
        };
        orig_ix[..n].copy_from_slice(&gi.quant.l3_enc[..n]);
    }

    // Pass 1: within-region pair RDOQ (split by region so
    // table/hlen/xlen/qmax are hoisted)
    {
        let mut r_bounds = [0i32; 4];
        r_bounds[0] = 0;
        r_bounds[1] = Min(r0_end, bigv);
        r_bounds[2] = Min(r1_end, bigv);
        r_bounds[3] = bigv;
        for reg in 0..3 {
            let rs = r_bounds[reg as usize];
            let re = r_bounds[(reg + 1) as usize];
            let tbl = gi.huffman.table_select[reg as usize];
            let qmax = fq_tbl_max(tbl);
            if rs >= re
                || tbl == 0
                || tbl >= 32
                || ht[tbl as usize].hlen.is_empty()
                || ht[tbl as usize].xlen == 0
            {
                continue;
            }
            let hlen = ht[tbl as usize].hlen;
            let xlen = ht[tbl as usize].xlen as i32;
            let is_esc = tbl >= 16;
            let mut i = rs;
            while i < re {
                let mut cur_b = -1;
                if gi.quant.l3_enc[i as usize] == 0 && gi.quant.l3_enc[(i + 1) as usize] == 0 {
                    let b0 = b_of[i as usize];
                    let b1 = b_of[(i + 1) as usize];
                    let th0 = if b0 >= 0 && pen[b0 as usize] > 0.0 {
                        0.25f32
                    } else {
                        0.5945f32
                    };
                    let th1 = if b1 >= 0 && pen[b1 as usize] > 0.0 {
                        0.25f32
                    } else {
                        0.5945f32
                    };
                    if (b0 < 0 || xrpow[i as usize] * istep[b0 as usize] < th0)
                        && (b1 < 0 || xrpow[(i + 1) as usize] * istep[b1 as usize] < th1)
                    {
                        i += 2;
                        continue;
                    }
                }
                for lane in 0..2 {
                    let idx = i + lane;
                    let bb = b_of[idx as usize];
                    let mut best_dJ = -1e-7f32;
                    let mut best_noise = 0.0f32;
                    let mut best_eq = 0.0f32;
                    let mut best_dist = 0.0f32;
                    let mut best_pen = 0.0f32;
                    if bb < 0 {
                        continue;
                    }
                    let q0 = gi.quant.l3_enc[idx as usize];
                    if q0 == 0
                        && (q0 >= qmax
                            || xrpow[idx as usize] * istep[bb as usize]
                                < if pen[bb as usize] > 0.0 {
                                    0.25f32
                                } else {
                                    0.5945f32
                                })
                    {
                        continue;
                    }
                    if cur_b < 0 {
                        let ix0_v = gi.quant.l3_enc[i as usize];
                        let ix1_v = gi.quant.l3_enc[(i + 1) as usize];
                        if !is_esc {
                            cur_b = hlen[(ix0_v * xlen + ix1_v) as usize] as i32;
                        } else {
                            let xc = if ix0_v >= 15 { 15 } else { ix0_v };
                            let yc = if ix1_v >= 15 { 15 } else { ix1_v };
                            cur_b = hlen[(xc * 16 + yc) as usize] as i32
                                + ((ix0_v >= 15) as i32 + (ix1_v >= 15) as i32) * xlen;
                        }
                    }
                    let mut best_q = q0;
                    {
                        let mut cands = [0i32; 2];
                        let mut nc = 0;
                        let ax = ax_arr[idx as usize];
                        let qold_v = pow43_t[q0 as usize] * step[bb as usize];
                        let old_err2 = (ax - qold_v) * (ax - qold_v);
                        let old_q2 = qold_v * qold_v;
                        let en_b = u.en[bb as usize];
                        if q0 > 0 {
                            cands[nc as usize] = q0 - 1;
                            nc += 1;
                        }
                        if q0 < qmax && (q0 > 0 || xrpow[idx as usize] * istep[bb as usize] >= 0.25)
                        {
                            cands[nc as usize] = q0 + 1;
                            nc += 1;
                        }
                        for ci in 0..nc {
                            let qn = cands[ci as usize];
                            let nx = if lane == 0 {
                                qn
                            } else {
                                gi.quant.l3_enc[i as usize]
                            };
                            let ny = if lane == 1 {
                                qn
                            } else {
                                gi.quant.l3_enc[(i + 1) as usize]
                            };
                            let nb_v = if !is_esc {
                                hlen[(nx * xlen + ny) as usize] as i32
                            } else {
                                let xc = if nx >= 15 { 15 } else { nx };
                                let yc = if ny >= 15 { 15 } else { ny };
                                hlen[(xc * 16 + yc) as usize] as i32
                                    + ((nx >= 15) as i32 + (ny >= 15) as i32) * xlen
                            };
                            let db = nb_v - cur_b;
                            // On normal rounding (v<2), q0 is
                            // MSE-optimal so q0+1 (when pen==0) and
                            // q0-1 (for v<=2, since deadzone only
                            // rounds down and deq<0 cannot reduce
                            // pen) both guarantee dnoise >= 0 ->
                            // skip before pow43_t[qn] when db >= 0!
                            if db >= 0
                                && ((qn > q0 && c.v[bb as usize] < 2 && pen[bb as usize] == 0.0)
                                    || (qn < q0 && c.v[bb as usize] <= 2))
                            {
                                if u.env_beta[bb as usize] == 0.0
                                    && u.p_lo_b[bb as usize] == p_base
                                    && u.p_hi_b[bb as usize] == p_hi_u
                                {
                                    continue;
                                }
                                if raw_ok[bb as usize] == 0 {
                                    raw_dist[bb as usize] = fq_dist_fast(
                                        p_base,
                                        p_hi_u,
                                        u.wxa[bb as usize],
                                        noise[bb as usize],
                                        u.inv_xmin[bb as usize],
                                    );
                                    raw_ok[bb as usize] = 1;
                                    if noise[bb as usize] > 0.0 {
                                        let pe_s = if p_hi_u > 0.0
                                            && noise[bb as usize] > u.xmin[bb as usize]
                                        {
                                            p_hi_u
                                        } else {
                                            p_base
                                        };
                                        raw_slope[bb as usize] =
                                            pe_s * raw_dist[bb as usize] / noise[bb as usize];
                                    } else {
                                        raw_slope[bb as usize] = 0.0;
                                    }
                                }
                                if (raw_dist[bb as usize] - dist[bb as usize]) + lambda * db as f32
                                    >= best_dJ
                                {
                                    continue;
                                }
                            }
                            let qnew_v = pow43_t[qn as usize] * step[bb as usize];
                            let dnoise = (ax - qnew_v) * (ax - qnew_v) - old_err2;
                            let deq = qnew_v * qnew_v - old_q2;
                            if db >= 0 && dnoise >= 0.0 && (pen[bb as usize] == 0.0 || deq <= 0.0) {
                                if u.env_beta[bb as usize] == 0.0
                                    && u.p_lo_b[bb as usize] == p_base
                                    && u.p_hi_b[bb as usize] == p_hi_u
                                {
                                    continue;
                                }
                                if raw_ok[bb as usize] == 0 {
                                    raw_dist[bb as usize] = fq_dist_fast(
                                        p_base,
                                        p_hi_u,
                                        u.wxa[bb as usize],
                                        noise[bb as usize],
                                        u.inv_xmin[bb as usize],
                                    );
                                    raw_ok[bb as usize] = 1;
                                    if noise[bb as usize] > 0.0 {
                                        let pe_s = if p_hi_u > 0.0
                                            && noise[bb as usize] > u.xmin[bb as usize]
                                        {
                                            p_hi_u
                                        } else {
                                            p_base
                                        };
                                        raw_slope[bb as usize] =
                                            pe_s * raw_dist[bb as usize] / noise[bb as usize];
                                    } else {
                                        raw_slope[bb as usize] = 0.0;
                                    }
                                }
                                if (raw_dist[bb as usize] - dist[bb as usize]) + lambda * db as f32
                                    >= best_dJ
                                {
                                    continue;
                                }
                            }
                            // Exact global convex/concave
                            // lower-bound prune (zero divides in
                            // inner loop!)
                            {
                                let no_pen_gain = deq <= 0.0
                                    || pen[bb as usize] == 0.0
                                    || eq[bb as usize] + deq <= en_b * h_floor;
                                let pen_lb = if no_pen_gain {
                                    0.0f32
                                } else {
                                    -lpks * pen[bb as usize]
                                };
                                if noise[bb as usize] > 0.0 {
                                    if raw_ok[bb as usize] == 0 {
                                        if u.env_beta[bb as usize] == 0.0
                                            && u.p_lo_b[bb as usize] == p_base
                                            && u.p_hi_b[bb as usize] == p_hi_u
                                        {
                                            raw_dist[bb as usize] = dist[bb as usize];
                                        } else {
                                            raw_dist[bb as usize] = fq_dist_fast(
                                                p_base,
                                                p_hi_u,
                                                u.wxa[bb as usize],
                                                noise[bb as usize],
                                                u.inv_xmin[bb as usize],
                                            );
                                        }
                                        raw_ok[bb as usize] = 1;
                                        let pe_s = if p_hi_u > 0.0
                                            && noise[bb as usize] > u.xmin[bb as usize]
                                        {
                                            p_hi_u
                                        } else {
                                            p_base
                                        };
                                        raw_slope[bb as usize] =
                                            pe_s * raw_dist[bb as usize] / noise[bb as usize];
                                    }
                                    let rd_cur = raw_dist[bb as usize];
                                    let adj_best = best_dJ - (rd_cur - dist[bb as usize]);
                                    let mut skip = false;
                                    if cc_u {
                                        if dnoise > 0.0 {
                                            let need = adj_best - lambda * db as f32 - pen_lb;
                                            if need <= 0.0 {
                                                skip = true;
                                            } else {
                                                let pe = if p_hi_u > 0.0
                                                    && noise[bb as usize] > u.xmin[bb as usize]
                                                {
                                                    p_hi_u
                                                } else {
                                                    p_base
                                                };
                                                if 0.998f32 * rd_cur * pe * dnoise
                                                    >= need
                                                        * (noise[bb as usize]
                                                            + (1.0f32 - pe) * dnoise)
                                                {
                                                    skip = true;
                                                }
                                            }
                                        } else if dnoise < 0.0
                                            && 1.002f32 * rd_cur * dnoise
                                                + (lambda * db as f32 + pen_lb - adj_best)
                                                    * noise[bb as usize]
                                                >= 0.0
                                        {
                                            skip = true;
                                        }
                                    } else if cv_u {
                                        let lb_dD = raw_slope[bb as usize]
                                            * dnoise
                                            * if dnoise > 0.0 { 0.995f32 } else { 1.005f32 };
                                        if lb_dD + pen_lb + lambda * db as f32 >= adj_best {
                                            skip = true;
                                        }
                                    } else if pw_u {
                                        let n_cur = noise[bb as usize];
                                        let n_new = n_cur + dnoise;
                                        let xm = u.xmin[bb as usize];
                                        if n_cur <= xm && n_new <= xm {
                                            if dnoise > 0.0 {
                                                let need = adj_best - lambda * db as f32 - pen_lb;
                                                if need <= 0.0
                                                    || 0.998f32 * rd_cur * p_base * dnoise
                                                        >= need
                                                            * (n_cur + (1.0f32 - p_base) * dnoise)
                                                {
                                                    skip = true;
                                                }
                                            } else if dnoise < 0.0
                                                && 1.002f32 * rd_cur * dnoise
                                                    + (lambda * db as f32 + pen_lb - adj_best)
                                                        * n_cur
                                                    >= 0.0
                                            {
                                                skip = true;
                                            }
                                        } else if n_cur >= xm && n_new >= xm {
                                            let lb_dD = raw_slope[bb as usize]
                                                * dnoise
                                                * if dnoise > 0.0 { 0.995f32 } else { 1.005f32 };
                                            if lb_dD + pen_lb + lambda * db as f32 >= adj_best {
                                                skip = true;
                                            }
                                        }
                                    }
                                    if skip {
                                        continue;
                                    }
                                }
                            }
                            let nn = Max(0.0f32, noise[bb as usize] + dnoise);
                            let ne = Max(0.0f32, eq[bb as usize] + deq);
                            let nd = fq_dist_fast(
                                p_base,
                                p_hi_u,
                                u.wxa[bb as usize],
                                nn,
                                u.inv_xmin[bb as usize],
                            );
                            let np = if has_pen[bb as usize] != 0 {
                                fq_hole_pen_fast(
                                    u.kn[bb as usize],
                                    hole_p,
                                    h_scale,
                                    h_floor,
                                    ne,
                                    en_b,
                                    u.inv_en[bb as usize],
                                )
                            } else {
                                0.0
                            };
                            let dJ = (nd - dist[bb as usize])
                                + lpks * (np - pen[bb as usize])
                                + lambda * db as f32;
                            if dJ < best_dJ {
                                best_dJ = dJ;
                                best_q = qn;
                                best_noise = nn;
                                best_eq = ne;
                                best_dist = nd;
                                best_pen = np;
                            }
                        }
                    }
                    if best_q != q0 {
                        gi.quant.l3_enc[idx as usize] = best_q;
                        cur_b = -1; // invalidate hoisted cur_b for lane 1
                        any_chg = 1;
                        if bb < SBMAX_l as i32 {
                            dirty_b |= 1u32 << bb;
                        }
                        tot_D += best_dist - dist[bb as usize];
                        tot_pen += best_pen - pen[bb as usize];
                        noise[bb as usize] = best_noise;
                        eq[bb as usize] = best_eq;
                        dist[bb as usize] = best_dist;
                        raw_dist[bb as usize] = best_dist;
                        raw_ok[bb as usize] = 1;
                        if best_noise > 0.0 {
                            let pe_s = if p_hi_u > 0.0 && best_noise > u.xmin[bb as usize] {
                                p_hi_u
                            } else {
                                p_base
                            };
                            raw_slope[bb as usize] = pe_s * best_dist / best_noise;
                        } else {
                            raw_slope[bb as usize] = 0.0;
                        }
                        if u.env_beta[bb as usize] == 0.0
                            && u.p_lo_b[bb as usize] == p_base
                            && u.p_hi_b[bb as usize] == p_hi_u
                        {
                            eff_n[bb as usize] = best_noise;
                            eff_inv_n[bb as usize] = if best_noise > 0.0 {
                                1.0 / best_noise
                            } else {
                                0.0
                            };
                        } else {
                            eff_dist_ok[bb as usize] = 0;
                        }
                        pen[bb as usize] = best_pen;
                    }
                }
                // Joint 2D pair RDOQ omitted in C (redundant with
                // single-line RDOQ passes).
                i += 2;
            }
        }
    }

    // Pass 2: within-count1 quadruple RDOQ
    {
        let tc1: &[u8] = if gi.huffman.count1table_select != 0 {
            &t33l
        } else {
            &t32l
        };
        let mut th_p2 = [0.0f32; SFBMAX];
        let mut p2_skip_z = [0u8; SFBMAX];
        for b in 0..u.nb {
            let thr_f = if pen[b as usize] > 0.0 {
                0.25f32
            } else {
                0.5945f32
            };
            th_p2[b as usize] = if istep[b as usize] > 0.0 {
                thr_f / istep[b as usize]
            } else {
                FQ_BIG
            };
            p2_skip_z[b as usize] =
                if c.v[b as usize] < 2 && pen[b as usize] == 0.0 && u.env_beta[b as usize] == 0.0 {
                    1
                } else {
                    0
                };
        }
        let mut i = bigv;
        while i + 3 < c1_end {
            let mut p_old = ((gi.quant.l3_enc[i as usize] * 2 + gi.quant.l3_enc[(i + 1) as usize])
                * 2
                + gi.quant.l3_enc[(i + 2) as usize])
                * 2
                + gi.quant.l3_enc[(i + 3) as usize];
            let mut skip_quad = false;
            if p_old == 0 {
                let b0 = b_of[i as usize];
                if b0 >= 0 && b0 == b_of[(i + 3) as usize] {
                    // Both t32l and t33l strictly increase bits on
                    // any 0->1 flip; on normal bands without
                    // penalty/envelope, 0->1 also increases noise
                    // so it can never win.
                    if p2_skip_z[b0 as usize] != 0
                        || (xrpow[i as usize] < th_p2[b0 as usize]
                            && xrpow[(i + 1) as usize] < th_p2[b0 as usize]
                            && xrpow[(i + 2) as usize] < th_p2[b0 as usize]
                            && xrpow[(i + 3) as usize] < th_p2[b0 as usize])
                    {
                        skip_quad = true;
                    }
                }
            }
            if !skip_quad {
                for lane in 0..4 {
                    let idx = i + lane;
                    let bb = b_of[idx as usize];
                    if bb < 0 {
                        continue;
                    }
                    let q0 = gi.quant.l3_enc[idx as usize];
                    let qn = q0 ^ 1;
                    if qn == 1
                        && (p2_skip_z[bb as usize] != 0 || xrpow[idx as usize] < th_p2[bb as usize])
                    {
                        continue;
                    }
                    let p_new = p_old ^ (1 << (3 - lane));
                    let db = tc1[p_new as usize] as i32 - tc1[p_old as usize] as i32;
                    let ax = ax_arr[idx as usize];
                    let st_v = step[bb as usize];
                    let (dnoise, deq) = if q0 == 1 {
                        (st_v * (2.0f32 * ax - st_v), -(st_v * st_v))
                    } else {
                        (st_v * (st_v - 2.0f32 * ax), st_v * st_v)
                    };
                    if db >= 0
                        && dnoise >= 0.0
                        && u.env_beta[bb as usize] == 0.0
                        && (pen[bb as usize] == 0.0 || deq <= 0.0)
                    {
                        continue;
                    }
                    let nn = Max(0.0f32, noise[bb as usize] + dnoise);
                    let ne = Max(0.0f32, eq[bb as usize] + deq);
                    let en_new = fq_eff_noise_m(
                        gfc,
                        nn,
                        ne,
                        u.en[bb as usize],
                        u.sqrt_en[bb as usize],
                        u.env_beta[bb as usize],
                    );
                    if eff_dist_ok[bb as usize] != 0 && eff_n[bb as usize] > 0.0 {
                        if db >= 0
                            && en_new >= eff_n[bb as usize]
                            && (pen[bb as usize] == 0.0 || deq <= 0.0)
                        {
                            continue;
                        }
                        let no_pg = deq <= 0.0
                            || pen[bb as usize] == 0.0
                            || ne <= u.en[bb as usize] * h_floor;
                        let p_lb = if no_pg {
                            0.0f32
                        } else {
                            -lpks * pen[bb as usize]
                        };
                        if fq_eff_prune_skip(
                            u.p_lo_b[bb as usize],
                            u.p_hi_b[bb as usize],
                            u.xmin[bb as usize],
                            eff_n[bb as usize],
                            eff_inv_n[bb as usize],
                            en_new,
                            dist[bb as usize],
                            p_lb,
                            lambda,
                            db,
                            -1e-7f32,
                        ) != 0
                        {
                            continue;
                        }
                    }
                    let nd = fq_dist_fast(
                        u.p_lo_b[bb as usize],
                        u.p_hi_b[bb as usize],
                        u.wxa[bb as usize],
                        en_new,
                        u.inv_xmin[bb as usize],
                    );
                    let np = if has_pen[bb as usize] != 0 {
                        fq_hole_pen_fast(
                            u.kn[bb as usize],
                            hole_p,
                            h_scale,
                            h_floor,
                            ne,
                            u.en[bb as usize],
                            u.inv_en[bb as usize],
                        )
                    } else {
                        0.0
                    };
                    let dJ = (nd - dist[bb as usize])
                        + lpks * (np - pen[bb as usize])
                        + lambda * db as f32;
                    if dJ < -1e-7f32 {
                        gi.quant.l3_enc[idx as usize] = qn;
                        p_old = p_new;
                        any_chg = 1;
                        if bb < SBMAX_l as i32 {
                            dirty_b |= 1u32 << bb;
                        }
                        tot_D += nd - dist[bb as usize];
                        tot_pen += np - pen[bb as usize];
                        noise[bb as usize] = nn;
                        eq[bb as usize] = ne;
                        eff_n[bb as usize] = en_new;
                        eff_inv_n[bb as usize] = if en_new > 0.0 { 1.0 / en_new } else { 0.0 };
                        eff_dist_ok[bb as usize] = 1;
                        dist[bb as usize] = nd;
                        pen[bb as usize] = np;
                        if np == 0.0 && pen[bb as usize] == 0.0 {
                            th_p2[bb as usize] = if istep[bb as usize] > 0.0 {
                                0.5945f32 / istep[bb as usize]
                            } else {
                                FQ_BIG
                            };
                            p2_skip_z[bb as usize] =
                                if c.v[bb as usize] < 2 && u.env_beta[bb as usize] == 0.0 {
                                    1
                                } else {
                                    0
                                };
                        } else if np > 0.0 {
                            th_p2[bb as usize] = if istep[bb as usize] > 0.0 {
                                0.25f32 / istep[bb as usize]
                            } else {
                                FQ_BIG
                            };
                            p2_skip_z[bb as usize] = 0;
                        }
                    }
                }
                // Exact joint subset drop across active lanes of
                // the count1 4-tuple (only when >= 2 lanes nonzero)
                if p_old & (p_old - 1) != 0 {
                    let mut nz_l = [0i32; 4];
                    let mut nz_b = [0i32; 4];
                    let mut nz_dn = [0.0f32; 4];
                    let mut nz_de = [0.0f32; 4];
                    let mut nz_n: i32 = 0;
                    let mut same_b = 1;
                    for lane in 0..4 {
                        let idx = i + lane;
                        let bb = b_of[idx as usize];
                        if bb >= 0 && gi.quant.l3_enc[idx as usize] == 1 {
                            let ax = ax_arr[idx as usize];
                            let qv = step[bb as usize];
                            nz_l[nz_n as usize] = lane;
                            nz_b[nz_n as usize] = bb;
                            nz_dn[nz_n as usize] = qv * (2.0f32 * ax - qv);
                            nz_de[nz_n as usize] = -(qv * qv);
                            if nz_n > 0 && bb != nz_b[0] {
                                same_b = 0;
                            }
                            nz_n += 1;
                        }
                    }
                    if nz_n >= 2 {
                        let b_old = tc1[p_old as usize] as i32;
                        let mut best_sub: i32 = -1;
                        let mut best_dJ = -1e-7f32;
                        let nsub = (1 << nz_n) - 1;
                        for sub in 0..nsub {
                            let pc =
                                (sub & 1) + ((sub >> 1) & 1) + ((sub >> 2) & 1) + ((sub >> 3) & 1);
                            if pc == nz_n - 1 {
                                continue; // single-lane drops already tested
                            }
                            if same_b != 0 {
                                let mut p_new = p_old;
                                let bb = nz_b[0];
                                let mut dn_s = 0.0f32;
                                let mut de_s = 0.0f32;
                                for k_l in 0..nz_n {
                                    if (sub >> k_l) & 1 == 0 {
                                        p_new ^= 1 << (3 - nz_l[k_l as usize]);
                                        dn_s += nz_dn[k_l as usize];
                                        de_s += nz_de[k_l as usize];
                                    }
                                }
                                let db = tc1[p_new as usize] as i32 - b_old;
                                let nn = Max(0.0f32, noise[bb as usize] + dn_s);
                                let ne = Max(0.0f32, eq[bb as usize] + de_s);
                                let en_new = fq_eff_noise_m(
                                    gfc,
                                    nn,
                                    ne,
                                    u.en[bb as usize],
                                    u.sqrt_en[bb as usize],
                                    u.env_beta[bb as usize],
                                );
                                // de_s < 0 so hole penalty can only
                                // increase (p_lb = 0.0f)
                                if eff_dist_ok[bb as usize] != 0
                                    && eff_n[bb as usize] > 0.0
                                    && fq_eff_prune_skip(
                                        u.p_lo_b[bb as usize],
                                        u.p_hi_b[bb as usize],
                                        u.xmin[bb as usize],
                                        eff_n[bb as usize],
                                        eff_inv_n[bb as usize],
                                        en_new,
                                        dist[bb as usize],
                                        0.0,
                                        lambda,
                                        db,
                                        best_dJ,
                                    ) != 0
                                {
                                    continue;
                                }
                                let nd = fq_dist_fast(
                                    u.p_lo_b[bb as usize],
                                    u.p_hi_b[bb as usize],
                                    u.wxa[bb as usize],
                                    en_new,
                                    u.inv_xmin[bb as usize],
                                );
                                let np = if has_pen[bb as usize] != 0 {
                                    fq_hole_pen_fast(
                                        u.kn[bb as usize],
                                        hole_p,
                                        h_scale,
                                        h_floor,
                                        ne,
                                        u.en[bb as usize],
                                        u.inv_en[bb as usize],
                                    )
                                } else {
                                    0.0
                                };
                                let dJ_s = (nd - dist[bb as usize])
                                    + lpks * (np - pen[bb as usize])
                                    + lambda * db as f32;
                                if dJ_s < best_dJ {
                                    best_dJ = dJ_s;
                                    best_sub = sub;
                                }
                            } else {
                                let mut p_new = p_old;
                                let mut nb_chg = 0;
                                let mut b_chg = [0i32; 4];
                                let mut dn_b = [0.0f32; 4];
                                let mut de_b = [0.0f32; 4];
                                let mut dD_s = 0.0f32;
                                let mut dP_s = 0.0f32;
                                for k_l in 0..nz_n {
                                    if (sub >> k_l) & 1 == 0 {
                                        let bb = nz_b[k_l as usize];
                                        p_new ^= 1 << (3 - nz_l[k_l as usize]);
                                        let mut found: i32 = -1;
                                        for bi in 0..nb_chg {
                                            if b_chg[bi as usize] == bb {
                                                found = bi;
                                                break;
                                            }
                                        }
                                        if found < 0 {
                                            found = nb_chg;
                                            nb_chg += 1;
                                            b_chg[found as usize] = bb;
                                        }
                                        dn_b[found as usize] += nz_dn[k_l as usize];
                                        de_b[found as usize] += nz_de[k_l as usize];
                                    }
                                }
                                let db = tc1[p_new as usize] as i32 - b_old;
                                for k_l in 0..nb_chg {
                                    let bb = b_chg[k_l as usize];
                                    let nn = Max(0.0f32, noise[bb as usize] + dn_b[k_l as usize]);
                                    let ne = Max(0.0f32, eq[bb as usize] + de_b[k_l as usize]);
                                    let nd = fq_dist_fast(
                                        u.p_lo_b[bb as usize],
                                        u.p_hi_b[bb as usize],
                                        u.wxa[bb as usize],
                                        fq_eff_noise_m(
                                            gfc,
                                            nn,
                                            ne,
                                            u.en[bb as usize],
                                            u.sqrt_en[bb as usize],
                                            u.env_beta[bb as usize],
                                        ),
                                        u.inv_xmin[bb as usize],
                                    );
                                    let np = if has_pen[bb as usize] != 0 {
                                        fq_hole_pen_fast(
                                            u.kn[bb as usize],
                                            hole_p,
                                            h_scale,
                                            h_floor,
                                            ne,
                                            u.en[bb as usize],
                                            u.inv_en[bb as usize],
                                        )
                                    } else {
                                        0.0
                                    };
                                    dD_s += nd - dist[bb as usize];
                                    dP_s += np - pen[bb as usize];
                                }
                                let dJ_s = dD_s + lpks * dP_s + lambda * db as f32;
                                if dJ_s < best_dJ {
                                    best_dJ = dJ_s;
                                    best_sub = sub;
                                }
                            }
                        }
                        if best_sub >= 0 {
                            let mut nb_chg = 0;
                            let mut b_chg = [0i32; 4];
                            for k_l in 0..nz_n {
                                if (best_sub >> k_l) & 1 == 0 {
                                    let ln = nz_l[k_l as usize];
                                    let idx = i + ln;
                                    let bb = nz_b[k_l as usize];
                                    gi.quant.l3_enc[idx as usize] = 0;
                                    any_chg = 1;
                                    if bb < SBMAX_l as i32 {
                                        dirty_b |= 1u32 << bb;
                                    }
                                    noise[bb as usize] =
                                        Max(0.0f32, noise[bb as usize] + nz_dn[k_l as usize]);
                                    eq[bb as usize] =
                                        Max(0.0f32, eq[bb as usize] + nz_de[k_l as usize]);
                                    let mut found = 0;
                                    for bi in 0..nb_chg {
                                        if b_chg[bi as usize] == bb {
                                            found = 1;
                                            break;
                                        }
                                    }
                                    if found == 0 {
                                        b_chg[nb_chg as usize] = bb;
                                        nb_chg += 1;
                                    }
                                }
                            }
                            for k_l in 0..nb_chg {
                                let bb = b_chg[k_l as usize];
                                let en_b2 = fq_eff_noise_m(
                                    gfc,
                                    noise[bb as usize],
                                    eq[bb as usize],
                                    u.en[bb as usize],
                                    u.sqrt_en[bb as usize],
                                    u.env_beta[bb as usize],
                                );
                                let nd = fq_dist_fast(
                                    u.p_lo_b[bb as usize],
                                    u.p_hi_b[bb as usize],
                                    u.wxa[bb as usize],
                                    en_b2,
                                    u.inv_xmin[bb as usize],
                                );
                                let np = if has_pen[bb as usize] != 0 {
                                    fq_hole_pen_fast(
                                        u.kn[bb as usize],
                                        hole_p,
                                        h_scale,
                                        h_floor,
                                        eq[bb as usize],
                                        u.en[bb as usize],
                                        u.inv_en[bb as usize],
                                    )
                                } else {
                                    0.0
                                };
                                tot_D += nd - dist[bb as usize];
                                tot_pen += np - pen[bb as usize];
                                eff_n[bb as usize] = en_b2;
                                eff_inv_n[bb as usize] =
                                    if en_b2 > 0.0 { 1.0 / en_b2 } else { 0.0 };
                                eff_dist_ok[bb as usize] = 1;
                                dist[bb as usize] = nd;
                                pen[bb as usize] = np;
                                if np == 0.0 {
                                    th_p2[bb as usize] = if istep[bb as usize] > 0.0 {
                                        0.5945f32 / istep[bb as usize]
                                    } else {
                                        FQ_BIG
                                    };
                                    p2_skip_z[bb as usize] =
                                        if c.v[bb as usize] < 2 && u.env_beta[bb as usize] == 0.0 {
                                            1
                                        } else {
                                            0
                                        };
                                } else {
                                    th_p2[bb as usize] = if istep[bb as usize] > 0.0 {
                                        0.25f32 / istep[bb as usize]
                                    } else {
                                        FQ_BIG
                                    };
                                    p2_skip_z[bb as usize] = 0;
                                }
                            }
                        }
                    }
                }
            }
            i += 4;
        }
    }

    // Pass 2b (c1_fill): exact RDOQ 0->1 quad-completion inside
    // active HF count1 quads
    if fp.c1_fill != 0 && c1_end > bigv {
        let tc1: &[u8] = if gi.huffman.count1table_select != 0 {
            &t33l
        } else {
            &t32l
        };
        let mut i = bigv;
        while i + 3 < c1_end {
            let p_old = ((gi.quant.l3_enc[i as usize] * 2 + gi.quant.l3_enc[(i + 1) as usize]) * 2
                + gi.quant.l3_enc[(i + 2) as usize])
                * 2
                + gi.quant.l3_enc[(i + 3) as usize];
            let b_old = tc1[p_old as usize] as i32;
            let mut z_l = [0i32; 4];
            let mut z_b = [0i32; 4];
            let mut z_dn = [0.0f32; 4];
            let mut z_de = [0.0f32; 4];
            let mut z_n: i32 = 0;
            let mut best_sub: i32 = -1;
            let mut same_b = 1;
            let mut best_dJ = -1e-7f32;
            if p_old != 0 && p_old != 15 {
                for lane in 0..4 {
                    let idx = i + lane;
                    let bb = b_of[idx as usize];
                    if gi.quant.l3_enc[idx as usize] == 0
                        && bb >= 15
                        && u.env_beta[bb as usize] > 0.01
                        && eq[bb as usize] < u.en[bb as usize] * 0.98
                    {
                        let ax = ax_arr[idx as usize];
                        let qv = step[bb as usize];
                        z_l[z_n as usize] = lane;
                        z_b[z_n as usize] = bb;
                        z_dn[z_n as usize] = qv * (qv - 2.0f32 * ax);
                        z_de[z_n as usize] = qv * qv;
                        if z_n > 0 && bb != z_b[0] {
                            same_b = 0;
                        }
                        z_n += 1;
                    }
                }
                if z_n > 0 {
                    for sub in 1..(1 << z_n) {
                        if same_b != 0 {
                            let mut p_new = p_old;
                            let bb = z_b[0];
                            let mut dn_s = 0.0f32;
                            let mut de_s = 0.0f32;
                            for k_l in 0..z_n {
                                if (sub >> k_l) & 1 != 0 {
                                    p_new |= 1 << (3 - z_l[k_l as usize]);
                                    dn_s += z_dn[k_l as usize];
                                    de_s += z_de[k_l as usize];
                                }
                            }
                            let db = tc1[p_new as usize] as i32 - b_old;
                            let nn = Max(0.0f32, noise[bb as usize] + dn_s);
                            let ne = Max(0.0f32, eq[bb as usize] + de_s);
                            let en_new = fq_eff_noise_m(
                                gfc,
                                nn,
                                ne,
                                u.en[bb as usize],
                                u.sqrt_en[bb as usize],
                                u.env_beta[bb as usize],
                            );
                            if eff_dist_ok[bb as usize] != 0 && eff_n[bb as usize] > 0.0 {
                                let no_pg =
                                    pen[bb as usize] == 0.0 || ne <= u.en[bb as usize] * h_floor;
                                let p_lb = if no_pg {
                                    0.0f32
                                } else {
                                    -lpks * pen[bb as usize]
                                };
                                if fq_eff_prune_skip(
                                    u.p_lo_b[bb as usize],
                                    u.p_hi_b[bb as usize],
                                    u.xmin[bb as usize],
                                    eff_n[bb as usize],
                                    eff_inv_n[bb as usize],
                                    en_new,
                                    dist[bb as usize],
                                    p_lb,
                                    lambda,
                                    db,
                                    best_dJ,
                                ) != 0
                                {
                                    continue;
                                }
                            }
                            let nd = fq_dist_fast(
                                u.p_lo_b[bb as usize],
                                u.p_hi_b[bb as usize],
                                u.wxa[bb as usize],
                                en_new,
                                u.inv_xmin[bb as usize],
                            );
                            let np = if has_pen[bb as usize] != 0 {
                                fq_hole_pen_fast(
                                    u.kn[bb as usize],
                                    hole_p,
                                    h_scale,
                                    h_floor,
                                    ne,
                                    u.en[bb as usize],
                                    u.inv_en[bb as usize],
                                )
                            } else {
                                0.0
                            };
                            let dJ_s = (nd - dist[bb as usize])
                                + lpks * (np - pen[bb as usize])
                                + lambda * db as f32;
                            if dJ_s < best_dJ {
                                best_dJ = dJ_s;
                                best_sub = sub;
                            }
                        } else {
                            let mut p_new = p_old;
                            let mut nb_chg = 0;
                            let mut b_chg = [0i32; 4];
                            let mut dn_b = [0.0f32; 4];
                            let mut de_b = [0.0f32; 4];
                            let mut dD_s = 0.0f32;
                            let mut dP_s = 0.0f32;
                            for k_l in 0..z_n {
                                if (sub >> k_l) & 1 != 0 {
                                    let bb = z_b[k_l as usize];
                                    p_new |= 1 << (3 - z_l[k_l as usize]);
                                    let mut found: i32 = -1;
                                    for bi in 0..nb_chg {
                                        if b_chg[bi as usize] == bb {
                                            found = bi;
                                            break;
                                        }
                                    }
                                    if found < 0 {
                                        found = nb_chg;
                                        nb_chg += 1;
                                        b_chg[found as usize] = bb;
                                    }
                                    dn_b[found as usize] += z_dn[k_l as usize];
                                    de_b[found as usize] += z_de[k_l as usize];
                                }
                            }
                            let db = tc1[p_new as usize] as i32 - b_old;
                            for k_l in 0..nb_chg {
                                let bb = b_chg[k_l as usize];
                                let nn = Max(0.0f32, noise[bb as usize] + dn_b[k_l as usize]);
                                let ne = Max(0.0f32, eq[bb as usize] + de_b[k_l as usize]);
                                let nd = fq_dist_fast(
                                    u.p_lo_b[bb as usize],
                                    u.p_hi_b[bb as usize],
                                    u.wxa[bb as usize],
                                    fq_eff_noise_m(
                                        gfc,
                                        nn,
                                        ne,
                                        u.en[bb as usize],
                                        u.sqrt_en[bb as usize],
                                        u.env_beta[bb as usize],
                                    ),
                                    u.inv_xmin[bb as usize],
                                );
                                let np = if has_pen[bb as usize] != 0 {
                                    fq_hole_pen_fast(
                                        u.kn[bb as usize],
                                        hole_p,
                                        h_scale,
                                        h_floor,
                                        ne,
                                        u.en[bb as usize],
                                        u.inv_en[bb as usize],
                                    )
                                } else {
                                    0.0
                                };
                                dD_s += nd - dist[bb as usize];
                                dP_s += np - pen[bb as usize];
                            }
                            let dJ_s = dD_s + lpks * dP_s + lambda * db as f32;
                            if dJ_s < best_dJ {
                                best_dJ = dJ_s;
                                best_sub = sub;
                            }
                        }
                    }
                    if best_sub > 0 {
                        let mut nb_chg = 0;
                        let mut b_chg = [0i32; 4];
                        for k_l in 0..z_n {
                            if (best_sub >> k_l) & 1 != 0 {
                                let ln = z_l[k_l as usize];
                                let idx = i + ln;
                                let bb = z_b[k_l as usize];
                                gi.quant.l3_enc[idx as usize] = 1;
                                any_chg = 1;
                                if bb < SBMAX_l as i32 {
                                    dirty_b |= 1u32 << bb;
                                }
                                noise[bb as usize] =
                                    Max(0.0f32, noise[bb as usize] + z_dn[k_l as usize]);
                                eq[bb as usize] = Max(0.0f32, eq[bb as usize] + z_de[k_l as usize]);
                                let mut found = 0;
                                for bi in 0..nb_chg {
                                    if b_chg[bi as usize] == bb {
                                        found = 1;
                                        break;
                                    }
                                }
                                if found == 0 {
                                    b_chg[nb_chg as usize] = bb;
                                    nb_chg += 1;
                                }
                            }
                        }
                        for k_l in 0..nb_chg {
                            let bb = b_chg[k_l as usize];
                            let en_b2 = fq_eff_noise_m(
                                gfc,
                                noise[bb as usize],
                                eq[bb as usize],
                                u.en[bb as usize],
                                u.sqrt_en[bb as usize],
                                u.env_beta[bb as usize],
                            );
                            let nd = fq_dist_fast(
                                u.p_lo_b[bb as usize],
                                u.p_hi_b[bb as usize],
                                u.wxa[bb as usize],
                                en_b2,
                                u.inv_xmin[bb as usize],
                            );
                            let np = if has_pen[bb as usize] != 0 {
                                fq_hole_pen_fast(
                                    u.kn[bb as usize],
                                    hole_p,
                                    h_scale,
                                    h_floor,
                                    eq[bb as usize],
                                    u.en[bb as usize],
                                    u.inv_en[bb as usize],
                                )
                            } else {
                                0.0
                            };
                            tot_D += nd - dist[bb as usize];
                            tot_pen += np - pen[bb as usize];
                            eff_n[bb as usize] = en_b2;
                            eff_inv_n[bb as usize] = if en_b2 > 0.0 { 1.0 / en_b2 } else { 0.0 };
                            eff_dist_ok[bb as usize] = 1;
                            dist[bb as usize] = nd;
                            pen[bb as usize] = np;
                        }
                    }
                }
            }
            i += 4;
        }
    }

    // Pass 3: exact backward count1 -> rzero tail trim
    if c1_end > bigv {
        let tc1: &[u8] = if gi.huffman.count1table_select != 0 {
            &t33l
        } else {
            &t32l
        };
        let mut tnoise = noise;
        let mut teq = eq;
        let mut tdist = dist;
        let mut tpen = pen;
        let mut acc_dD = 0.0f32;
        let mut acc_dpen = 0.0f32;
        let mut best_dJ = -1e-7f32;
        let mut acc_bits = 0;
        let mut best_cut = -1;
        let mut i = c1_end - 4;
        while i >= bigv {
            let p = ((gi.quant.l3_enc[i as usize] * 2 + gi.quant.l3_enc[(i + 1) as usize]) * 2
                + gi.quant.l3_enc[(i + 2) as usize])
                * 2
                + gi.quant.l3_enc[(i + 3) as usize];
            let mut nb_chg = 0;
            let mut b_chg = [0i32; 4];
            acc_bits += tc1[p as usize] as i32;
            for lane in 0..4 {
                let idx = i + lane;
                let bb = b_of[idx as usize];
                if bb >= 0 && gi.quant.l3_enc[idx as usize] > 0 {
                    let ax = ax_arr[idx as usize];
                    let qv = pow43_t[gi.quant.l3_enc[idx as usize] as usize] * step[bb as usize];
                    tnoise[bb as usize] = Max(
                        0.0f32,
                        tnoise[bb as usize] + ax * ax - (ax - qv) * (ax - qv),
                    );
                    teq[bb as usize] = Max(0.0f32, teq[bb as usize] - qv * qv);
                    let mut seen = 0;
                    for bi in 0..nb_chg {
                        if b_chg[bi as usize] == bb {
                            seen = 1;
                            break;
                        }
                    }
                    if seen == 0 {
                        b_chg[nb_chg as usize] = bb;
                        nb_chg += 1;
                    }
                }
            }
            for lane in 0..nb_chg {
                let bb = b_chg[lane as usize];
                let nd = fq_dist_fast(
                    u.p_lo_b[bb as usize],
                    u.p_hi_b[bb as usize],
                    u.wxa[bb as usize],
                    fq_eff_noise_m(
                        gfc,
                        tnoise[bb as usize],
                        teq[bb as usize],
                        u.en[bb as usize],
                        u.sqrt_en[bb as usize],
                        u.env_beta[bb as usize],
                    ),
                    u.inv_xmin[bb as usize],
                );
                let np = if has_pen[bb as usize] != 0 {
                    fq_hole_pen_fast(
                        u.kn[bb as usize],
                        hole_p,
                        h_scale,
                        h_floor,
                        teq[bb as usize],
                        u.en[bb as usize],
                        u.inv_en[bb as usize],
                    )
                } else {
                    0.0
                };
                acc_dD += nd - tdist[bb as usize];
                acc_dpen += np - tpen[bb as usize];
                tdist[bb as usize] = nd;
                tpen[bb as usize] = np;
            }
            let dJ = acc_dD + lpks * acc_dpen - lambda * acc_bits as f32;
            if dJ < best_dJ {
                best_dJ = dJ;
                best_cut = i;
            }
            i -= 4;
        }
        if best_cut >= 0 {
            let mut p3_chg: u64 = 0;
            for i in best_cut..c1_end {
                let bb = b_of[i as usize];
                if bb >= 0 && gi.quant.l3_enc[i as usize] > 0 {
                    let ax = ax_arr[i as usize];
                    let qv = pow43_t[gi.quant.l3_enc[i as usize] as usize] * step[bb as usize];
                    noise[bb as usize] =
                        Max(0.0f32, noise[bb as usize] + ax * ax - (ax - qv) * (ax - qv));
                    eq[bb as usize] = Max(0.0f32, eq[bb as usize] - qv * qv);
                    p3_chg |= 1u64 << bb;
                    gi.quant.l3_enc[i as usize] = 0;
                    any_chg = 1;
                    if bb < SBMAX_l as i32 {
                        dirty_b |= 1u32 << bb;
                    }
                }
            }
            for b in 0..u.nb {
                if (p3_chg >> b) & 1 != 0 {
                    let en_b3 = fq_eff_noise_m(
                        gfc,
                        noise[b as usize],
                        eq[b as usize],
                        u.en[b as usize],
                        u.sqrt_en[b as usize],
                        u.env_beta[b as usize],
                    );
                    let nd = fq_dist_fast(
                        u.p_lo_b[b as usize],
                        u.p_hi_b[b as usize],
                        u.wxa[b as usize],
                        en_b3,
                        u.inv_xmin[b as usize],
                    );
                    let np = if has_pen[b as usize] != 0 {
                        fq_hole_pen_fast(
                            u.kn[b as usize],
                            hole_p,
                            h_scale,
                            h_floor,
                            eq[b as usize],
                            u.en[b as usize],
                            u.inv_en[b as usize],
                        )
                    } else {
                        0.0
                    };
                    tot_D += nd - dist[b as usize];
                    tot_pen += np - pen[b as usize];
                    eff_n[b as usize] = en_b3;
                    eff_dist_ok[b as usize] = 1;
                    dist[b as usize] = nd;
                    pen[b as usize] = np;
                }
            }
            c1_end = best_cut;
        }
    }

    // Pass 5: exact rzero -> count1 HF air rescue on zeroed
    // diffuse HF bands (b=17..21)
    if u.u_air_on != 0
        && u.is_short == 0
        && u.is_side_u == 0
        && (u.stereo_t_u > 0.001
            || u.env_beta[17] > 0.20
            || u.env_beta[18] > 0.20
            || u.env_beta[19] > 0.20
            || u.env_beta[20] > 0.20)
        && have_hc != 0
        && cfg.use_best_huffman == 1
        && gi.granule.block_type == NORM_TYPE
    {
        let mut cur_hb = 0;
        let mut p5_inited = 0;
        let mut cur_c1_end = c1_end;
        let mut cur_Jr = 0.0f32;
        let mut b_r = 17;
        while b_r < u.nb && b_r < SBMAX_l as i32 {
            let st_r = u.start[b_r as usize];
            let n_r = u.start[(b_r + 1) as usize] - st_r;
            if u.env_beta[b_r as usize] > 0.20 && u.en[b_r as usize] > 1e-18 {
                let coded = if (dirty_b >> b_r) & 1 != 0 {
                    fq_max_i32(&gi.quant.l3_enc[st_r as usize..], n_r) > 0
                } else {
                    hc_p.bm[b_r as usize] > 0
                };
                if !coded {
                    let min_bits_r = 2 + if st_r > cur_c1_end {
                        (st_r - cur_c1_end) >> 2
                    } else {
                        0
                    };
                    if dist[b_r as usize] + lpks * pen[b_r as usize] > lambda * min_bits_r as f32 {
                        let mut s_r = c.g
                            - if b_r < u.nsf {
                                mult * (c.sf[b_r as usize]
                                    + if c.pre != 0 { pretab[b_r as usize] } else { 0 })
                            } else {
                                0
                            };
                        if s_r < -FQ_SOFF {
                            s_r = -FQ_SOFF;
                        }
                        if s_r >= 300 {
                            s_r = 299;
                        }
                        if u.mxp[b_r as usize] * t.fq_istep[(s_r + FQ_SOFF) as usize] >= u.air_thr_u
                        {
                            let mut ax_r = [0.0f32; SAMPLES_PER_GRANULE];
                            let mut ix_r = [0i32; SAMPLES_PER_GRANULE];
                            let mut n_air = 0.0f32;
                            let mut eq_air = 0.0f32;
                            for ii_r in 0..n_r {
                                ax_r[ii_r as usize] = xr[(st_r + ii_r) as usize].abs();
                            }
                            let qb_r = if fp.quad_bias > 0.0 {
                                fp.quad_bias
                            } else {
                                fq_nn_mus_w[1025]
                            };
                            let dith_r = if fp.air_mono > 0.0 || fp.short_air > 0.0 {
                                0.25f32
                            } else {
                                0.0f32
                            };
                            let qdyn_r = if fp.quad_bias > 0.0 { 1 } else { 0 };
                            let mx_r = fq_quant_air_c1(
                                &xrpow[st_r as usize..],
                                &ax_r,
                                n_r,
                                s_r,
                                st_r,
                                u.en[b_r as usize],
                                u.air_target_u,
                                u.air_thr_u,
                                qb_r,
                                u.frame_seed_u.wrapping_add((b_r as u32).wrapping_mul(131)),
                                dith_r,
                                qdyn_r,
                                &mut ix_r,
                                Some(&mut n_air),
                                Some(&mut eq_air),
                            );
                            if mx_r == 1 {
                                if p5_inited == 0 {
                                    if dirty_b != 0 {
                                        for sb in 0..SBMAX_l as i32 {
                                            if (dirty_b >> sb) & 1 != 0 {
                                                fq_hcache_update_band(
                                                    hc_p,
                                                    &gi.quant.l3_enc,
                                                    sfb_l,
                                                    sb,
                                                );
                                            }
                                        }
                                        dirty_b = 0;
                                    }
                                    cur_hb = if any_chg != 0 {
                                        fq_huff_bits_cached(gfc, gi, hc_p, None)
                                    } else {
                                        orig_huff
                                    };
                                    cur_Jr = tot_D + lambda * cur_hb as f32 + lpks * tot_pen;
                                    p5_inited = 1;
                                }
                                let nd = fq_dist_fast(
                                    u.p_lo_b[b_r as usize],
                                    u.p_hi_b[b_r as usize],
                                    u.wxa[b_r as usize],
                                    fq_eff_noise_m(
                                        gfc,
                                        n_air,
                                        eq_air,
                                        u.en[b_r as usize],
                                        u.sqrt_en[b_r as usize],
                                        u.env_beta[b_r as usize],
                                    ),
                                    u.inv_xmin[b_r as usize],
                                );
                                let np = if has_pen[b_r as usize] != 0 {
                                    fq_hole_pen_fast(
                                        u.kn[b_r as usize],
                                        hole_p,
                                        h_scale,
                                        h_floor,
                                        eq_air,
                                        u.en[b_r as usize],
                                        u.inv_en[b_r as usize],
                                    )
                                } else {
                                    0.0
                                };
                                let dDP =
                                    (nd - dist[b_r as usize]) + lpks * (np - pen[b_r as usize]);
                                let nh_lim = if lambda > 1e-20 {
                                    ((cur_Jr - 1e-7f32 - (tot_D + lpks * tot_pen + dDP)) / lambda)
                                        .floor() as i32
                                } else {
                                    LARGE_BITS
                                };
                                if nh_lim >= 0 {
                                    let saved_bm = hc_p.bm[b_r as usize];
                                    let saved_hc = hc_p.have_cls;
                                    let mut saved_ba = [0u64; 7];
                                    for cc_r in 0..7 {
                                        saved_ba[cc_r as usize] =
                                            hc_p.bacc[cc_r as usize][b_r as usize];
                                    }
                                    gi.quant.l3_enc[st_r as usize..(st_r + n_r) as usize]
                                        .copy_from_slice(&ix_r[..n_r as usize]);
                                    fq_hcache_update_band(hc_p, &gi.quant.l3_enc, sfb_l, b_r);
                                    let nh_r =
                                        fq_huff_bits_cached_lim(gfc, gi, hc_p, None, nh_lim + 1);
                                    let mut accepted = false;
                                    if nh_r <= nh_lim {
                                        let tJ_r = (tot_D + (nd - dist[b_r as usize]))
                                            + lambda * nh_r as f32
                                            + lpks * (tot_pen + (np - pen[b_r as usize]));
                                        if tJ_r < cur_Jr - 1e-7f32 {
                                            tot_D += nd - dist[b_r as usize];
                                            tot_pen += np - pen[b_r as usize];
                                            noise[b_r as usize] = n_air;
                                            eq[b_r as usize] = eq_air;
                                            dist[b_r as usize] = nd;
                                            pen[b_r as usize] = np;
                                            cur_hb = nh_r;
                                            cur_Jr = tJ_r;
                                            if st_r + n_r > cur_c1_end {
                                                cur_c1_end = st_r + n_r;
                                            }
                                            any_chg = 1;
                                            have_final_huff = 0;
                                            accepted = true;
                                        }
                                    }
                                    if !accepted {
                                        for v in &mut gi.quant.l3_enc
                                            [st_r as usize..(st_r + n_r) as usize]
                                        {
                                            *v = 0;
                                        }
                                        hc_p.bm[b_r as usize] = saved_bm;
                                        hc_p.have_cls = saved_hc;
                                        for cc_r in 0..7 {
                                            hc_p.bacc[cc_r as usize][b_r as usize] =
                                                saved_ba[cc_r as usize];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            b_r += 1;
        }
        let _ = cur_hb;
        let _ = cur_c1_end;
    }

    // Final exact gate
    {
        let mut final_lo = FqHlayout::default();
        let mut have_final_lo = 0;
        let final_huff;
        if have_final_huff != 0 {
            final_huff = cached_final_huff;
        } else if any_chg == 0 {
            if have_hc != 0 && hc_ok_out.is_some() {
                if let Some(v) = &mut hc_ok_out {
                    **v = 1;
                }
                if let Some(lo) = &mut lo_out {
                    **lo = orig_lo;
                }
                if u.is_short == 0 {
                    if let Some(bc) = &mut bc_out {
                        let mut vm: u32 = 0;
                        let mut sb = 0;
                        while sb < u.nb && sb < SBMAX_l as i32 {
                            if eff_dist_ok[sb as usize] != 0 {
                                bc.noise[sb as usize] = noise[sb as usize];
                                bc.eq[sb as usize] = eq[sb as usize];
                                bc.dist[sb as usize] = dist[sb as usize];
                                bc.pen[sb as usize] = pen[sb as usize];
                                vm |= 1u32 << sb;
                            }
                            sb += 1;
                        }
                        bc.valid_mask = vm;
                    }
                }
            }
            *D_out = orig_D;
            return orig_huff + gi.quant.part2_length;
        } else if have_hc != 0 {
            for sb in 0..SBMAX_l as i32 {
                if (dirty_b >> sb) & 1 != 0 {
                    fq_hcache_update_band(hc_p, &gi.quant.l3_enc, sfb_l, sb);
                }
            }
            final_huff = fq_huff_bits_cached(gfc, gi, hc_p, Some(&mut final_lo));
            have_final_lo = 1;
        } else if cfg.use_best_huffman == 1 && gi.granule.block_type == NORM_TYPE {
            final_huff = fq_huff_bits(gfc, gi);
        } else {
            fq_huff_final(gfc, gi);
            final_huff = gi.huffman.part2_3_length;
        }
        let final_J = tot_D + lambda * final_huff as f32 + lpks * tot_pen;
        if final_J >= orig_J {
            let n = if u.u_air_on != 0 {
                SAMPLES_PER_GRANULE
            } else {
                orig_c1_end as usize
            };
            gi.quant.l3_enc[..n].copy_from_slice(&orig_ix[..n]);
            if have_hc == 0 {
                fq_huff_final(gfc, gi);
            }
            *D_out = orig_D;
            return orig_huff + gi.quant.part2_length;
        }
        if have_final_lo != 0 && hc_ok_out.is_some() {
            if let Some(v) = &mut hc_ok_out {
                **v = 1;
            }
            if let Some(lo) = &mut lo_out {
                **lo = final_lo;
            }
            if u.is_short == 0 {
                if let Some(bc) = &mut bc_out {
                    let mut vm: u32 = 0;
                    let mut sb = 0;
                    while sb < u.nb && sb < SBMAX_l as i32 {
                        if eff_dist_ok[sb as usize] != 0 {
                            bc.noise[sb as usize] = noise[sb as usize];
                            bc.eq[sb as usize] = eq[sb as usize];
                            bc.dist[sb as usize] = dist[sb as usize];
                            bc.pen[sb as usize] = pen[sb as usize];
                            vm |= 1u32 << sb;
                        }
                        sb += 1;
                    }
                    bc.valid_mask = vm;
                }
            }
        }
        if let Some(v) = &mut dpen_out {
            **v = tot_pen - orig_pen;
        }
        *D_out = tot_D;
        final_huff + gi.quant.part2_length
    }
}

/// Port of `fq_rdoq()` (flame_quant.h:9767-9774): `fq_rdoq_ex`
/// without a prefilled cache/layout or original-D outputs.
#[allow(non_snake_case)]
pub fn fq_rdoq(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    gi: &mut GrInfo,
    u: &FqUnit,
    c: &FqChoice,
    xrpow: &[FLOAT],
    lambda: f32,
    ks: f32,
    D_out: &mut f32,
    hc_out: Option<&mut FqHcache>,
    lo_out: Option<&mut FqHlayout>,
    bc_out: Option<&mut FqBandCache>,
    hc_ok_out: Option<&mut i32>,
) -> i32 {
    fq_rdoq_ex(
        gfc, fp, gi, u, c, xrpow, lambda, ks, D_out, hc_out, lo_out, bc_out, hc_ok_out, 0, 0, None,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_bits_zero_table_and_small_table() {
        assert_eq!(fq_pair_bits(0, 5, 5), 0);
        // ht[1]: xlen 2, hlen = [1, 4, 3, 5]
        assert_eq!(fq_pair_bits(1, 0, 0), 1);
        assert_eq!(fq_pair_bits(1, 0, 1), 4);
        assert_eq!(fq_pair_bits(1, 1, 0), 3);
        assert_eq!(fq_pair_bits(1, 1, 1), 5);
    }

    #[test]
    fn pair_bits_escape_adds_linbits() {
        // ht[16]: linbits (xlen) 1; values >= 15 clip to 15 and
        // each escape adds linbits.
        // 15 itself already counts as an escape; larger values
        // clip to 15 and add the same linbits.
        assert_eq!(fq_pair_bits(16, 16, 15), fq_pair_bits(16, 15, 15));
        assert_eq!(fq_pair_bits(16, 100, 100), fq_pair_bits(16, 15, 15));
        assert_eq!(fq_pair_bits(23, 8191, 0), fq_pair_bits(23, 15, 0));
        // One escape at linbits 13 vs none: same clipped hlen
        // index would need x=15, so compare against the raw
        // table entry instead.
        assert_eq!(fq_pair_bits(23, 15, 0), ht[23].hlen[15 * 16] as i32 + 13);
    }

    #[test]
    fn tbl_max_values() {
        assert_eq!(fq_tbl_max(0), 0);
        assert_eq!(fq_tbl_max(1), 1); // xlen 2
        assert_eq!(fq_tbl_max(13), 15); // xlen 16
        assert_eq!(fq_tbl_max(16), 16); // 15 + linmax 1
        assert_eq!(fq_tbl_max(20), 78); // 15 + 63
        assert_eq!(fq_tbl_max(23), 8191); // capped
        assert_eq!(fq_tbl_max(31), 8191);
    }

    #[test]
    fn eff_prune_skip_no_change_no_prune() {
        // dn_e = 0 and db = 0: dJ = p_lb = 0 is not >= best_dJ
        // when best_dJ > 0, so no prune in any regime.
        assert_eq!(
            fq_eff_prune_skip(0.5, 0.0, 1.0, 0.5, 2.0, 0.5, 1.0, 0.0, 0.001, 0, 1.0),
            0
        );
        assert_eq!(
            fq_eff_prune_skip(1.5, 0.0, 1.0, 0.5, 2.0, 0.5, 1.0, 0.0, 0.001, 0, 1.0),
            0
        );
    }

    #[test]
    fn eff_prune_skip_large_bit_cost_prunes() {
        // Huge lambda*db alone exceeds best_dJ: convex regime
        // lower bound must prune.
        assert_eq!(
            fq_eff_prune_skip(1.5, 0.0, 1.0, 0.5, 2.0, 0.6, 1.0, 0.0, 1.0, 100, 0.001),
            1
        );
    }
}
