//! Port of the frame solver chunk of libmp3lame/flame_quant.h
//! (lines 11688-13519): `fq_frame_solve`, the single ~1,830-line
//! function that picks one frame's quantization against the
//! reservoir value curve `Vfut` — two-stage search-only + RDOQ
//! solve when RDOQ is on, the plain hill-climb otherwise, the
//! cannot-afford fallback bisection, then post-solve RDOQ Pass 4,
//! scalefactor polish (including the `if (0)` joint scfsi polish
//! and the `if (0)` 4b cliff clamping, ported as `if false` so
//! the translation stays complete), and the scalefac_compress
//! drop search.
//!
//! Only the scalar C paths are ported. The `FQ_NEON` variants
//! (the 4-wide `fabsf` fills of the `ax_b`/`ax0`/`ax1` arrays in
//! the polish passes) are skipped; the scalar loops store the
//! same values. The `FQ_CHECK` self-check blocks (cached-layout
//! and frame-bit-count verification, `fprintf` + `abort` on
//! mismatch) are not ported, as in the sibling chunks.
//!
//! C macros become `macro_rules!` with the same names and the
//! same multiple evaluation of their arguments (`FQ_KEEP`,
//! `FQ_TRY_COARSE`, `FQ_TRY_RDOQ`, `FQ_TRY`, `FQ_ENSURE_P4_BAND`);
//! like the C originals they reuse the enclosing `gr`/`ch` loop
//! variables. C out-pointers become `&mut` parameters; `Vfut`
//! (C: a pointer into the plan values, possibly offset by the
//! caller) becomes a slice the caller offsets. `memcpy`/`memset`/
//! `memcmp` become slice copies, `fill` and slice equality.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    unused_assignments,
    unused_variables
)]

use super::frame::{fq_curve_l2, fq_extend, fq_frame_eval};
use super::huff::{
    fq_hcache_init, fq_hcache_update_band, fq_hpairs, fq_hpairs_zero, fq_huff_bits_cached,
    fq_huff_bits_cached_lim, fq_huff_final, fq_huff_fixed_bits_b, fq_max_win_huff_bits,
};
use super::nn::fq_eff_noise_m;
use super::quant::{
    fq_dist_fast, fq_hole_pen_fast, fq_noise_band_ax_mx, fq_quant_band_fits, fq_quant_noise_fits,
};
use super::rdoq::{fq_rdoq, fq_realize};
use super::search::{fq_cap1, fq_cap2, fq_slen1, fq_slen2};
use super::{
    fq_tables, FqBandCache, FqChoice, FqFrame, FqHcache, FqHlayout, FqScratch, FQ_BIG, FQ_CLIMB,
    FQ_DEEPER, FQ_HMASK, FQ_SOFF,
};
use crate::quantize_pvt::{pow43, pretab};
use crate::tables::{ht, t32l, t33l};
use crate::types::{
    FlameParams, GrHuffman, GrQuant, LameInternalFlags, Max, Min, MpegChannelMode, SBMAX_l,
    MAX_BITS_PER_CHANNEL, NORM_TYPE, SAMPLES_PER_GRANULE, SFBMAX,
};

/// Port of `fq_frame_solve()` (flame_quant.h:11688-13519): solve
/// one frame against the reservoir value curve `vfut` (the value
/// of leaving `r` bytes in the reservoir, `r` in `0..=rcap`,
/// starting from `r0`), given the plan's `budget` for the frame.
/// Returns the frame's main-data bits; the winning quantization
/// is left in `f.tt`, its lambda in `l2_used` and its distortion
/// in `d_used`. `est_b_ratio`/`rdoq_d_ratio` are the running
/// search-only calibration ratios, updated in place.
pub fn fq_frame_solve(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    sc: &mut FqScratch,
    f: &mut FqFrame,
    budget: i32,
    vfut: &[f32],
    r0: i32,
    rcap: i32,
    est_b_ratio: &mut f32,
    rdoq_d_ratio: &mut f32,
    l2_used: &mut f64,
    d_used: &mut f32,
) -> i32 {
    let cfg = &gfc.cfg;
    let mut best_quant = [[GrQuant::default(); 2]; 2];
    let mut best_huff = [[GrHuffman::default(); 2]; 2];
    let mut best_hc = [[FqHcache::default(); 2]; 2];
    let mut best_lo = [[FqHlayout::default(); 2]; 2];
    let mut best_bc = [[FqBandCache::default(); 2]; 2];
    let mut best_ub = [[0i32; 2]; 2];
    let mut best_hc_ok = [[0i32; 2]; 2];
    let mut lo_u = [[FqHlayout::default(); 2]; 2];
    let mut u_bits = [[0i32; 2]; 2];
    let mut have_lo_u = [[0i32; 2]; 2];
    let mut gr: i32;
    let mut ch: i32;
    let mut it: i32;
    let mut best_bits: i32 = -1;
    let mut ok: i32 = 0;
    let mut best_in_tt: i32 = 0;
    let mut best_share = [0i32; 2];
    let mut best_D: f32 = 0.0;
    let mut ks: f32;
    let mut D: f32 = 0.0;
    let mut best_l2: f64 = f.pt_l2[0] as f64;

    // C macro FQ_KEEP (flame_quant.h:11706-11724).
    macro_rules! fq_keep {
        ($bits_:expr, $D_:expr, $l2_:expr) => {{
            best_bits = ($bits_);
            best_D = ($D_);
            best_l2 = ($l2_);
            best_share[0] = f.share[0];
            best_share[1] = f.share[1];
            best_in_tt = 0;
            gr = 0;
            while gr < cfg.mode_gr {
                ch = 0;
                while ch < cfg.channels_out {
                    best_quant[gr as usize][ch as usize] = f.tt[gr as usize][ch as usize].quant;
                    best_huff[gr as usize][ch as usize] = f.tt[gr as usize][ch as usize].huffman;
                    best_hc_ok[gr as usize][ch as usize] = sc.last_hc_valid[(gr * 2 + ch) as usize];
                    if best_hc_ok[gr as usize][ch as usize] != 0 {
                        best_hc[gr as usize][ch as usize] = sc.last_hc[(gr * 2 + ch) as usize];
                        best_lo[gr as usize][ch as usize] = sc.last_lo[(gr * 2 + ch) as usize];
                        best_bc[gr as usize][ch as usize] = sc.last_bc[(gr * 2 + ch) as usize];
                        best_ub[gr as usize][ch as usize] = sc.last_bits[(gr * 2 + ch) as usize];
                    }
                    ch += 1;
                }
                gr += 1;
            }
        }};
    }

    best_share[0] = 0;
    best_share[1] = 0;
    best_hc_ok = [[0; 2]; 2];
    have_lo_u = [[0; 2]; 2];
    sc.last_valid = [0; 4];
    sc.last_hc_valid = [0; 4];

    if f.unsampled == 0 && fp.rdoq > 0 {
        /*
         * Two-stage solve when RDOQ is enabled:
         * Stage 1: search-only (zero fq_realize / zero fq_huff_bits!) coarse lambda
         *          hill-climb using estbits * est_b_ratio and D * rdoq_D_ratio.
         *          Caches winning fq_choice[4] and share[2].
         * Stage 2: realizes Stage-1 winner ONCE, runs RDOQ (Passes 1-3), then uses
         *          exact Vfut marginal KKT slope to decide whether 0 or 1-2 extra
         *          RDOQ probes are needed. Pass 4 runs once on the final winner.
         */
        let mut l2: f64 = fq_curve_l2(f, budget);
        let mut bl2: f64 = l2;
        let mut step: f64 = FQ_CLIMB;
        let mut bJ: f32 = FQ_BIG;
        let mut J: f32 = 0.0;
        let rb_est: f32 = *est_b_ratio;
        let rD_est: f32 = *rdoq_d_ratio;
        let kkt_scale: f64 = if rD_est > 1e-6f32 {
            rb_est as f64 / rD_est as f64
        } else {
            1.0
        };
        let mut dir: i32;
        let mut n: i32 = 0;
        let mut pass: i32;
        let mut bits: i32 = 0;
        let mut est_bits_bl2: i32 = 0;
        let mut have_s1: i32 = 0;
        let mut last_r: i32 = -1;
        let mut last_raw_r: i32 = -1;
        let mut raw_D_bl2: f32 = 0.0f32;
        let mut s1_choice = [FqChoice::default(); 4];
        let mut s1_share = [0i32; 2];
        let mut s1_ok: i32 = 0;
        // C macro FQ_TRY_COARSE (flame_quant.h:11757-11782).
        macro_rules! fq_try_coarse {
            ($l2_:expr) => {{
                let bits_e_: i32;
                let shift_: i32;
                let r_: i32;
                let D_e_: f32;
                bits = fq_frame_eval(gfc, fp, sc, f, ($l2_), 1.0f32, &mut D, &mut ok, -1);
                bits_e_ = (bits as f32 * rb_est + 0.5f32) as i32;
                D_e_ = D * rD_est;
                shift_ = if f.mean_bits >= bits_e_ {
                    (f.mean_bits - bits_e_) / 8
                } else {
                    -((bits_e_ - f.mean_bits + 7) / 8)
                };
                r_ = r0 + shift_;
                n += 1;
                J = FQ_BIG;
                last_r = -1;
                last_raw_r = -1;
                if ok != 0 && r_ >= 0 {
                    last_raw_r = r_;
                    last_r = if r_ > rcap { rcap } else { r_ };
                    J = D_e_ + vfut[last_r as usize];
                    if J < bJ {
                        bJ = J;
                        bl2 = ($l2_);
                        est_bits_bl2 = bits;
                        raw_D_bl2 = D;
                        s1_ok = ok;
                        s1_share[0] = f.share[0];
                        s1_share[1] = f.share[1];
                        gr = 0;
                        while gr < cfg.mode_gr {
                            ch = 0;
                            while ch < cfg.channels_out {
                                s1_choice[(gr * 2 + ch) as usize] = sc.last[(gr * 2 + ch) as usize];
                                ch += 1;
                            }
                            gr += 1;
                        }
                        have_s1 = 1;
                    }
                }
            }};
        }
        fq_try_coarse!(l2);
        if J >= FQ_BIG {
            while l2 < 40.0 && J >= FQ_BIG && n < 24 {
                l2 += step;
                fq_try_coarse!(l2);
                step *= 1.5;
            }
        } else {
            let mut kkt_done: i32 = 0;
            if last_r == rcap && last_raw_r == rcap && rcap >= 1 {
                /* Exact one-sided KKT optimality check at full-reservoir boundary */
                let dV0: f32 = if rcap >= 2 {
                    (vfut[(rcap - 2) as usize] - vfut[rcap as usize]) * (1.0f32 / 16.0f32)
                } else {
                    (vfut[(rcap - 1) as usize] - vfut[rcap as usize]) * (1.0f32 / 8.0f32)
                };
                if dV0 > 1e-20f32 && l2 <= (dV0 as f64 * kkt_scale).log2() + 0.16 {
                    kkt_done = 1;
                }
            } else if last_r == 0 {
                /* Exact one-sided KKT optimality check at empty-reservoir boundary */
                if rcap == 0 {
                    kkt_done = 1;
                } else {
                    let dV0: f32 = if rcap >= 2 {
                        (vfut[0] - vfut[2]) * (1.0f32 / 16.0f32)
                    } else {
                        (vfut[0] - vfut[1]) * (1.0f32 / 8.0f32)
                    };
                    if dV0 <= 1e-20f32 || l2 >= (dV0 as f64 * kkt_scale).log2() - 0.16 {
                        kkt_done = 1;
                    }
                }
            }
            if kkt_done == 0 && last_r > 0 && last_r < rcap {
                let dV0: f32 = if last_r >= 2 && last_r + 2 <= rcap {
                    (vfut[(last_r - 2) as usize] - vfut[(last_r + 2) as usize]) * (1.0f32 / 32.0f32)
                } else {
                    (vfut[(last_r - 1) as usize] - vfut[(last_r + 1) as usize]) * (1.0f32 / 16.0f32)
                };
                if dV0 > 1e-20f32 {
                    let mut x0: f64 = l2;
                    let mut e0: f64 = x0 - (dV0 as f64 * kkt_scale).log2();
                    kkt_done = 1;
                    if e0.abs() >= 0.16 {
                        let mut d1: f64 = -e0;
                        let mut x1: f64;
                        let mut kit: i32;
                        if d1 > 0.75 {
                            d1 = 0.75;
                        }
                        if d1 < -0.75 {
                            d1 = -0.75;
                        }
                        x1 = x0 + 0.65 * d1;
                        if x1 < f.pt_l2[0] as f64 - 4.0 {
                            x1 = f.pt_l2[0] as f64 - 4.0;
                        }
                        kit = 0;
                        while kit < 2 {
                            if x1 < f.l2_floor && fq_extend(gfc, fp, f, f.l2_floor - FQ_DEEPER) == 0
                            {
                                f.l2_floor = -1e9;
                            }
                            fq_try_coarse!(x1);
                            if last_r <= 0 || last_r >= rcap {
                                /* hit reservoir boundary: one local check around winner */
                                let c: f64 = bl2;
                                let s1: f64 = 0.5 * step;
                                if c - s1 >= f.pt_l2[0] as f64 - 4.0 && ((c - s1) - x0).abs() > 0.03
                                {
                                    if c - s1 < f.l2_floor
                                        && fq_extend(gfc, fp, f, f.l2_floor - FQ_DEEPER) == 0
                                    {
                                        f.l2_floor = -1e9;
                                    }
                                    fq_try_coarse!(c - s1);
                                }
                                if ((c + s1) - x0).abs() > 0.03 {
                                    fq_try_coarse!(c + s1);
                                }
                                break;
                            }
                            {
                                let dV1: f32 = if last_r >= 2 && last_r + 2 <= rcap {
                                    (vfut[(last_r - 2) as usize] - vfut[(last_r + 2) as usize])
                                        * (1.0f32 / 32.0f32)
                                } else {
                                    (vfut[(last_r - 1) as usize] - vfut[(last_r + 1) as usize])
                                        * (1.0f32 / 16.0f32)
                                };
                                if dV1 <= 1e-20f32 {
                                    break;
                                }
                                {
                                    let e1: f64 = x1 - (dV1 as f64 * kkt_scale).log2();
                                    let mut x2: f64;
                                    if e1.abs() < 0.16 {
                                        break;
                                    }
                                    if (e1 - e0) * (x1 - x0) > 1e-6 {
                                        x2 = x1 - e1 * (x1 - x0) / (e1 - e0);
                                        if x2 > x1 + 0.5 {
                                            x2 = x1 + 0.5;
                                        }
                                        if x2 < x1 - 0.5 {
                                            x2 = x1 - 0.5;
                                        }
                                    } else {
                                        let mut d2: f64 = -0.65 * e1;
                                        if d2 > 0.5 {
                                            d2 = 0.5;
                                        }
                                        if d2 < -0.5 {
                                            d2 = -0.5;
                                        }
                                        x2 = x1 + d2;
                                    }
                                    if x2 < f.pt_l2[0] as f64 - 4.0 {
                                        x2 = f.pt_l2[0] as f64 - 4.0;
                                    }
                                    if (x2 - x1).abs() < 0.05 || (x2 - x0).abs() < 0.05 {
                                        break;
                                    }
                                    x0 = x1;
                                    e0 = e1;
                                    x1 = x2;
                                }
                            }
                            kit += 1;
                        }
                    }
                }
            }
            if kkt_done == 0 {
                let bits_e0: i32 = (bits as f32 * rb_est + 0.5f32) as i32;
                dir = if bits_e0 > budget { 1 } else { -1 };
                pass = 0;
                while pass < 2 {
                    let mut moved: i32 = 0;
                    loop {
                        let c: f64 = bl2;
                        let nxt: f64 = c + dir as f64 * step;
                        if dir < 0 && nxt < f.pt_l2[0] as f64 - 4.0 {
                            break;
                        }
                        if dir < 0
                            && nxt < f.l2_floor
                            && fq_extend(gfc, fp, f, f.l2_floor - FQ_DEEPER) == 0
                        {
                            f.l2_floor = -1e9;
                        }
                        fq_try_coarse!(nxt);
                        if bl2 == c {
                            break;
                        }
                        moved = 1;
                    }
                    if moved != 0 {
                        break;
                    }
                    pass += 1;
                    dir = -dir;
                }
                {
                    let c: f64 = bl2;
                    let s1: f64 = 0.5 * step;
                    if c - s1 >= f.pt_l2[0] as f64 - 4.0 {
                        if c - s1 < f.l2_floor && fq_extend(gfc, fp, f, f.l2_floor - FQ_DEEPER) == 0
                        {
                            f.l2_floor = -1e9;
                        }
                        fq_try_coarse!(c - s1);
                    }
                    fq_try_coarse!(c + s1);
                }
            }
        }

        /* Stage 2: exact realize + RDOQ (Passes 1-3) on Stage-1 winner, then KKT-slope check */
        l2 = bl2;
        bJ = FQ_BIG;
        n = 0;
        step = 0.5 * FQ_CLIMB;
        {
            let mut cur_r2: i32 = -1;
            let mut raw_r2: i32 = -1;
            // C macro FQ_TRY_RDOQ (flame_quant.h:11939-11955).
            macro_rules! fq_try_rdoq {
                ($l2_:expr) => {{
                    let shift_: i32;
                    let r_: i32;
                    bits = fq_frame_eval(gfc, fp, sc, f, ($l2_), 1.0f32, &mut D, &mut ok, 1);
                    shift_ = if f.mean_bits >= bits {
                        (f.mean_bits - bits) / 8
                    } else {
                        -((bits - f.mean_bits + 7) / 8)
                    };
                    r_ = r0 + shift_;
                    n += 1;
                    J = FQ_BIG;
                    if ok != 0 && r_ >= 0 {
                        J = D + vfut[(if r_ > rcap { rcap } else { r_ }) as usize];
                        if J < bJ {
                            bJ = J;
                            bl2 = ($l2_);
                            raw_r2 = r_;
                            cur_r2 = if r_ > rcap { rcap } else { r_ };
                            fq_keep!(bits, D, ($l2_));
                        }
                    }
                }};
            }
            if have_s1 != 0 && s1_ok != 0 {
                /* Realize Stage-1 winner ONCE (will_rdoq=1 skips pre-RDOQ huff count) + run RDOQ directly */
                let lam_s1: f32 = 2.0f64.powf(bl2) as f32;
                let shift_: i32;
                let r_: i32;
                bits = 0;
                D = 0.0f32;
                ok = 1;
                f.share[0] = s1_share[0];
                f.share[1] = s1_share[1];
                gr = 0;
                while gr < cfg.mode_gr {
                    ch = 0;
                    while ch < cfg.channels_out {
                        let ui = (gr * 2 + ch) as usize;
                        if f.units[ui].active != 0 {
                            let c = s1_choice[ui];
                            let mut b_u: i32;
                            let mut d_u: f32;
                            // Split f's fields so tt can be mutated while
                            // units/xrpow are read (C: separate pointers).
                            let FqFrame {
                                tt, units, xrpow, ..
                            } = &mut *f;
                            b_u = fq_realize(
                                gfc,
                                fp,
                                &mut tt[gr as usize][ch as usize],
                                &units[ui],
                                &c,
                                &xrpow[gr as usize][ch as usize],
                                1,
                            );
                            d_u = c.D;
                            sc.last_hc_valid[ui] = 0;
                            if b_u <= MAX_BITS_PER_CHANNEL {
                                b_u = fq_rdoq(
                                    gfc,
                                    fp,
                                    &mut tt[gr as usize][ch as usize],
                                    &units[ui],
                                    &c,
                                    &xrpow[gr as usize][ch as usize],
                                    lam_s1,
                                    1.0f32,
                                    &mut d_u,
                                    Some(&mut sc.last_hc[ui]),
                                    Some(&mut sc.last_lo[ui]),
                                    Some(&mut sc.last_bc[ui]),
                                    Some(&mut sc.last_hc_valid[ui]),
                                );
                            }
                            sc.last[ui] = c;
                            sc.last_bits[ui] = b_u;
                            sc.last_D[ui] = d_u;
                            sc.last_l2[ui] = bl2;
                            sc.last_rdoq[ui] = 1;
                            sc.last_valid[ui] = 1;
                            if b_u > MAX_BITS_PER_CHANNEL {
                                ok = 0;
                            }
                            bits += b_u;
                            D += d_u;
                        }
                        ch += 1;
                    }
                    gr += 1;
                }
                shift_ = if f.mean_bits >= bits {
                    (f.mean_bits - bits) / 8
                } else {
                    -((bits - f.mean_bits + 7) / 8)
                };
                r_ = r0 + shift_;
                n += 1;
                J = FQ_BIG;
                if ok != 0 && r_ >= 0 {
                    J = D + vfut[(if r_ > rcap { rcap } else { r_ }) as usize];
                    if J < bJ {
                        bJ = J;
                        raw_r2 = r_;
                        cur_r2 = if r_ > rcap { rcap } else { r_ };
                        /* Defer heavy ~20KB FQ_KEEP copy until an actual second probe runs! */
                        best_bits = bits;
                        best_D = D;
                        best_l2 = bl2;
                        best_share[0] = f.share[0];
                        best_share[1] = f.share[1];
                        best_in_tt = 1;
                    }
                }
            } else {
                fq_try_rdoq!(l2);
            }
            if ok != 0 && bits > 0 && est_bits_bl2 > 0 {
                let rb_cur: f32 = bits as f32 / est_bits_bl2 as f32;
                if rb_cur > 0.80f32 && rb_cur < 1.20f32 {
                    *est_b_ratio = 0.95f32 * (*est_b_ratio) + 0.05f32 * rb_cur;
                }
            }
            if ok != 0 && D > 0.0f32 && raw_D_bl2 > 0.0f32 {
                let rD_cur: f32 = D / raw_D_bl2;
                if rD_cur > 0.75f32 && rD_cur < 1.15f32 {
                    *rdoq_d_ratio = 0.95f32 * (*rdoq_d_ratio) + 0.05f32 * rD_cur;
                }
            }
            if J >= FQ_BIG {
                let mut up_step: f64 = FQ_CLIMB;
                while l2 < 40.0 && J >= FQ_BIG && n < 24 {
                    l2 += up_step;
                    fq_try_rdoq!(l2);
                    up_step *= 1.5;
                }
            } else {
                /* Smart Stage-2 KKT check (interior + exact one-sided boundary KKT at r=rcap and r=0):
                skip when already optimal/within 0.16 of Vfut slope, else take a single damped jump! */
                let c0: f64 = bl2;
                let mut use_kkt: i32 = 0;
                let mut need_probe: i32 = 1;
                let mut l2_target: f64 = c0 + if bits > budget { step } else { -step };
                if best_D <= 1e-12f32 {
                    use_kkt = 1;
                    need_probe = 0;
                } else if cur_r2 > 0 && cur_r2 < rcap {
                    let dV: f32 = if cur_r2 >= 2 && cur_r2 + 2 <= rcap {
                        (vfut[(cur_r2 - 2) as usize] - vfut[(cur_r2 + 2) as usize])
                            * (1.0f32 / 32.0f32)
                    } else {
                        (vfut[(cur_r2 - 1) as usize] - vfut[(cur_r2 + 1) as usize])
                            * (1.0f32 / 16.0f32)
                    };
                    if dV > 1e-20f32 {
                        let l2_kkt: f64 = (dV as f64).log2();
                        let diff: f64 = l2_kkt - c0;
                        use_kkt = 1;
                        if diff.abs() < 0.50 {
                            need_probe = 0;
                        } else {
                            let mut jump: f64 = 0.80 * diff;
                            if jump > 0.30 {
                                jump = 0.30;
                            }
                            if jump < -0.30 {
                                jump = -0.30;
                            }
                            l2_target = c0 + jump;
                        }
                    }
                } else if cur_r2 == rcap {
                    /* Full reservoir: increasing l2 can never reduce Vfut[rcap], so never probe upward */
                    use_kkt = 1;
                    if raw_r2 > rcap {
                        /* Reservoir overflow: extra bits are free -> probe downward only */
                        l2_target = c0 - step;
                    } else if rcap >= 1 {
                        let dV: f32 = if rcap >= 2 {
                            (vfut[(rcap - 2) as usize] - vfut[rcap as usize]) * (1.0f32 / 16.0f32)
                        } else {
                            (vfut[(rcap - 1) as usize] - vfut[rcap as usize]) * (1.0f32 / 8.0f32)
                        };
                        if dV > 1e-20f32 {
                            let diff: f64 = (dV as f64).log2() - c0;
                            if diff >= -0.50 {
                                need_probe = 0;
                            } else {
                                let mut jump: f64 = 0.80 * diff;
                                if jump < -0.30 {
                                    jump = -0.30;
                                }
                                l2_target = c0 + jump;
                            }
                        } else {
                            l2_target = c0 - step;
                        }
                    } else {
                        need_probe = 0;
                    }
                } else if cur_r2 == 0 {
                    /* Empty reservoir: decreasing l2 is infeasible (r<0), so never probe downward */
                    use_kkt = 1;
                    if rcap >= 1 {
                        let dV: f32 = if rcap >= 2 {
                            (vfut[0] - vfut[2]) * (1.0f32 / 16.0f32)
                        } else {
                            (vfut[0] - vfut[1]) * (1.0f32 / 8.0f32)
                        };
                        if dV > 1e-20f32 {
                            let diff: f64 = (dV as f64).log2() - c0;
                            if diff <= 0.50 {
                                need_probe = 0;
                            } else {
                                let mut jump: f64 = 0.80 * diff;
                                if jump > 0.30 {
                                    jump = 0.30;
                                }
                                l2_target = c0 + jump;
                            }
                        } else {
                            need_probe = 0;
                        }
                    } else {
                        need_probe = 0;
                    }
                }
                if need_probe != 0 {
                    if best_in_tt != 0 {
                        fq_keep!(best_bits, best_D, best_l2);
                    }
                    if l2_target >= f.pt_l2[0] as f64 - 4.0 {
                        if l2_target < f.l2_floor
                            && fq_extend(gfc, fp, f, f.l2_floor - FQ_DEEPER) == 0
                        {
                            f.l2_floor = -1e9;
                        }
                        fq_try_rdoq!(l2_target);
                    }
                    if use_kkt == 0 && bl2 == c0 {
                        let alt: f64 = c0 + if bits > budget { -step } else { step };
                        if alt >= f.pt_l2[0] as f64 - 4.0 {
                            if alt < f.l2_floor
                                && fq_extend(gfc, fp, f, f.l2_floor - FQ_DEEPER) == 0
                            {
                                f.l2_floor = -1e9;
                            }
                            fq_try_rdoq!(alt);
                        }
                    }
                }
            }
        }
    } else if f.unsampled == 0 {
        /*
         * The curves the plan works on are estimates, but what it made of the
         * frames that follow says what every byte left in the reservoir is
         * worth. Starting where the plan expects the frame, take the real
         * quantization that is best with that: its distortion plus the value
         * of the reservoir it leaves.
         */
        let mut l2: f64 = fq_curve_l2(f, budget);
        let mut bl2: f64 = l2;
        let mut step: f64 = FQ_CLIMB;
        let mut bJ: f32 = FQ_BIG;
        let mut J: f32 = 0.0;
        let mut dir: i32;
        let mut n: i32 = 0;
        let mut pass: i32;
        let mut bits: i32 = 0;
        // C macro FQ_TRY (flame_quant.h:12122-12137).
        macro_rules! fq_try {
            ($l2_:expr) => {{
                let shift_: i32;
                let r_: i32;
                bits = fq_frame_eval(gfc, fp, sc, f, ($l2_), 1.0f32, &mut D, &mut ok, 0);
                shift_ = if f.mean_bits >= bits {
                    (f.mean_bits - bits) / 8
                } else {
                    -((bits - f.mean_bits + 7) / 8)
                };
                r_ = r0 + shift_;
                n += 1;
                J = FQ_BIG;
                if ok != 0 && r_ >= 0 {
                    J = D + vfut[(if r_ > rcap { rcap } else { r_ }) as usize];
                    if J < bJ {
                        bJ = J;
                        bl2 = ($l2_);
                        fq_keep!(bits, D, ($l2_));
                    }
                }
            }};
        }
        fq_try!(l2);
        if J >= FQ_BIG {
            /* does not fit: up until it does */
            while l2 < 40.0 && J >= FQ_BIG && n < 24 {
                l2 += step;
                fq_try!(l2);
                step *= 1.5;
            }
        } else {
            /* first towards what the plan wanted */
            dir = if bits > budget { 1 } else { -1 };
            pass = 0;
            while pass < 2 {
                let mut moved: i32 = 0;
                loop {
                    let c: f64 = bl2;
                    if dir < 0 && c - step < f.pt_l2[0] as f64 - 4.0 {
                        break;
                    }
                    if dir < 0 && c - step < f.l2_floor {
                        /* the tables do not go that far yet */
                        if fq_extend(gfc, fp, f, f.l2_floor - FQ_DEEPER) == 0 {
                            f.l2_floor = -1e9;
                        }
                    }
                    fq_try!(c + dir as f64 * step);
                    if bl2 == c {
                        break;
                    }
                    moved = 1;
                }
                if moved != 0 {
                    break;
                }
                pass += 1;
                dir = -dir;
            }
            {
                let mut ref_: i32;
                ref_ = 0;
                while ref_ < 2 {
                    let c: f64 = bl2;
                    step *= 0.5;
                    if c - step >= f.pt_l2[0] as f64 - 4.0 {
                        if c - step < f.l2_floor
                            && fq_extend(gfc, fp, f, f.l2_floor - FQ_DEEPER) == 0
                        {
                            f.l2_floor = -1e9;
                        }
                        fq_try!(c - step);
                    }
                    fq_try!(c + step);
                    ref_ += 1;
                }
            }
        }
    }
    if best_bits < 0 {
        /* cannot afford the cheapest point: raise lambda, and if that is not
        enough, make holes cheaper */
        ks = 1.0f32;
        loop {
            let mut lo: f64 = if f.unsampled != 0 {
                -40.0
            } else {
                f.pt_l2[(f.npts - 1) as usize] as f64
            };
            let mut hi: f64 = 40.0;
            if ks < 0.01f32 {
                ks = 0.0;
            }
            it = 0;
            while it < 14 {
                let mid: f64 = 0.5 * (lo + hi);
                let bits: i32 = fq_frame_eval(
                    gfc,
                    fp,
                    sc,
                    f,
                    mid,
                    ks,
                    &mut D,
                    &mut ok,
                    (fp.rdoq > 0) as i32,
                );
                if ok != 0 && bits <= budget {
                    hi = mid;
                    if bits > best_bits {
                        fq_keep!(bits, D, mid);
                    }
                } else {
                    lo = mid;
                }
                it += 1;
            }
            if best_bits >= 0 || ks == 0.0 {
                break;
            }
            ks *= 0.5f32;
        }
    }
    if best_bits >= 0 && best_in_tt == 0 {
        f.share[0] = best_share[0];
        f.share[1] = best_share[1];
        gr = 0;
        while gr < cfg.mode_gr {
            ch = 0;
            while ch < cfg.channels_out {
                f.tt[gr as usize][ch as usize].quant = best_quant[gr as usize][ch as usize];
                f.tt[gr as usize][ch as usize].huffman = best_huff[gr as usize][ch as usize];
                ch += 1;
            }
            gr += 1;
        }
    }
    /* Post-solve RDOQ Pass 4 (cliff clamping & big_values->count1 pull) + band scalefactor polish on the single winning frame */
    if (fp.rdoq > 0 || fp.sf_polish > 0) && best_bits >= 0 && cfg.use_best_huffman == 1 {
        let lam_use: f32 = 2.0f64.powf(best_l2) as f32;
        let hcap_f: f32 = if f.units[0].active != 0 && f.units[0].hcap_u > 0.0f32 {
            f.units[0].hcap_u
        } else {
            fp.hole_lam_cap
        };
        let lam_pen: f32 = if hcap_f > 0.0f32 && lam_use > hcap_f {
            hcap_f
        } else {
            lam_use
        };
        let mut cur_bits: i32 = best_bits;
        let mut cur_D: f32 = best_D;
        // Scalars read (never written) in the post-solve passes;
        // copied out so f's fields can be split below.
        let mean_bits: i32 = f.mean_bits;
        let share: [i32; 2] = f.share;
        let mode_ext: i32 = f.mode_ext;
        let cur_shift: i32 = if mean_bits >= cur_bits {
            (mean_bits - cur_bits) / 8
        } else {
            -((cur_bits - mean_bits + 7) / 8)
        };
        let mut cur_r: i32 = r0 + cur_shift;
        if cur_r >= 0 {
            let mut cur_V: f32 = vfut[(if cur_r > rcap { rcap } else { cur_r }) as usize];
            let mut pass_p: i32;
            let mut hc_u = [[FqHcache::default(); 2]; 2];
            let mut bc_u = [[FqBandCache::default(); 2]; 2];
            let sfb_l: &[i32] = &gfc.scalefac_band.l;
            let t = fq_tables();
            let pow_ = &*pow43;
            // Split f's fields so tt can be mutated while units and
            // xrpow are read (C: separate pointers into fq_frame).
            let FqFrame {
                tt, units, xrpow, ..
            } = &mut *f;
            gr = 0;
            while gr < cfg.mode_gr {
                ch = 0;
                while ch < cfg.channels_out {
                    let ui = (gr * 2 + ch) as usize;
                    bc_u[gr as usize][ch as usize].valid_mask = 0;
                    if units[ui].active == 0 {
                        u_bits[gr as usize][ch as usize] = 0;
                    } else if tt[gr as usize][ch as usize].granule.block_type == NORM_TYPE {
                        if (if best_in_tt != 0 {
                            sc.last_hc_valid[ui]
                        } else {
                            best_hc_ok[gr as usize][ch as usize]
                        }) != 0
                        {
                            hc_u[gr as usize][ch as usize] = if best_in_tt != 0 {
                                sc.last_hc[ui]
                            } else {
                                best_hc[gr as usize][ch as usize]
                            };
                            lo_u[gr as usize][ch as usize] = if best_in_tt != 0 {
                                sc.last_lo[ui]
                            } else {
                                best_lo[gr as usize][ch as usize]
                            };
                            bc_u[gr as usize][ch as usize] = if best_in_tt != 0 {
                                sc.last_bc[ui]
                            } else {
                                best_bc[gr as usize][ch as usize]
                            };
                            u_bits[gr as usize][ch as usize] = if best_in_tt != 0 {
                                sc.last_bits[ui]
                            } else {
                                best_ub[gr as usize][ch as usize]
                            };
                            have_lo_u[gr as usize][ch as usize] = 1;
                        } else if tt[gr as usize][ch as usize].granule.max_nonzero_coeff <= 0 {
                            lo_u[gr as usize][ch as usize] = FqHlayout::default();
                            hc_u[gr as usize][ch as usize] = FqHcache::default();
                            u_bits[gr as usize][ch as usize] =
                                tt[gr as usize][ch as usize].quant.part2_length;
                        } else {
                            fq_hcache_init(
                                &mut hc_u[gr as usize][ch as usize],
                                &tt[gr as usize][ch as usize].quant.l3_enc,
                                sfb_l,
                            );
                            u_bits[gr as usize][ch as usize] =
                                fq_huff_bits_cached(
                                    gfc,
                                    &tt[gr as usize][ch as usize],
                                    &mut hc_u[gr as usize][ch as usize],
                                    Some(&mut lo_u[gr as usize][ch as usize]),
                                ) + tt[gr as usize][ch as usize].quant.part2_length;
                            have_lo_u[gr as usize][ch as usize] = 1;
                        }
                    } else {
                        fq_huff_final(gfc, &mut tt[gr as usize][ch as usize]);
                        u_bits[gr as usize][ch as usize] =
                            tt[gr as usize][ch as usize].huffman.part2_3_length
                                + tt[gr as usize][ch as usize].quant.part2_length;
                    }
                    ch += 1;
                }
                gr += 1;
            }
            /* Run RDOQ Pass 4 (4a big_values->count1 pull + 4b table-class cliff clamping) */
            if fp.rdoq > 0 {
                ch = 0;
                while ch < cfg.channels_out {
                    gr = 0;
                    while gr < cfg.mode_gr {
                        let ui = (gr * 2 + ch) as usize;
                        let gi = &mut tt[gr as usize][ch as usize];
                        let u = &units[ui];
                        let hc = &mut hc_u[gr as usize][ch as usize];
                        let lo = &mut lo_u[gr as usize][ch as usize];
                        let bc = &mut bc_u[gr as usize][ch as usize];
                        let mult: i32 = 2 << gi.quant.scalefac_scale;
                        let mut b_of = [0i32; SAMPLES_PER_GRANULE];
                        let mut step_b = [0.0f32; SFBMAX];
                        let mut noise_b = [0.0f32; SFBMAX];
                        let mut eq_b = [0.0f32; SFBMAX];
                        let mut dist_b = [0.0f32; SFBMAX];
                        let mut pen_b = [0.0f32; SFBMAX];
                        let mut has_pen = [0u8; SFBMAX];
                        let mut band_ready: u64 = 0;
                        let mut b: i32;
                        let mut i: i32;
                        let mut bigv_now: i32 = lo.bigv;
                        if u.active != 0 && gi.granule.block_type == NORM_TYPE && bigv_now > 0 {
                            i = 0;
                            while i < bigv_now {
                                b_of[i as usize] = -1;
                                i += 1;
                            }
                            b = 0;
                            while b < u.nb && u.start[b as usize] < bigv_now {
                                let ie: i32 = Min(u.start[(b + 1) as usize], bigv_now);
                                i = u.start[b as usize];
                                while i < ie {
                                    b_of[i as usize] = b;
                                    i += 1;
                                }
                                b += 1;
                            }
                            // C macro FQ_ENSURE_P4_BAND
                            // (flame_quant.h:12323-12356).
                            macro_rules! fq_ensure_p4_band {
                                ($bb_:expr) => {{
                                    let b__: i32 = ($bb_);
                                    if ((band_ready >> b__) & 1u64) == 0 {
                                        let mut s__: i32 = gi.quant.global_gain;
                                        if b__ < u.nsf {
                                            s__ -= mult
                                                * (gi.quant.scalefac[b__ as usize]
                                                    + if gi.quant.preflag != 0 {
                                                        pretab[b__ as usize]
                                                    } else {
                                                        0
                                                    });
                                        }
                                        if s__ < -FQ_SOFF {
                                            s__ = -FQ_SOFF;
                                        }
                                        if s__ >= 300 {
                                            s__ = 299;
                                        }
                                        step_b[b__ as usize] = t.fq_step[(s__ + FQ_SOFF) as usize];
                                        has_pen[b__ as usize] = if u.kappa_u > 0.0f32
                                            && u.n_eff[b__ as usize] > 0
                                            && u.en[b__ as usize] > u.xmin[b__ as usize]
                                        {
                                            1
                                        } else {
                                            0
                                        };
                                        if b__ < SBMAX_l as i32
                                            && ((bc.valid_mask >> b__) & 1u32) != 0
                                        {
                                            noise_b[b__ as usize] = bc.noise[b__ as usize];
                                            eq_b[b__ as usize] = bc.eq[b__ as usize];
                                            dist_b[b__ as usize] = bc.dist[b__ as usize];
                                            pen_b[b__ as usize] = bc.pen[b__ as usize];
                                        } else {
                                            let mut ii__: i32;
                                            let st__: i32 = u.start[b__ as usize];
                                            let nw__: i32 = u.start[(b__ + 1) as usize] - st__;
                                            let mut ax__ = [0.0f32; SAMPLES_PER_GRANULE];
                                            let nb__: f32;
                                            let mut eb__: f32 = 0.0;
                                            ii__ = 0;
                                            while ii__ < nw__ {
                                                ax__[ii__ as usize] =
                                                    gi.granule.xr[(st__ + ii__) as usize].abs();
                                                ii__ += 1;
                                            }
                                            nb__ = fq_noise_band_ax_mx(
                                                &ax__,
                                                &gi.quant.l3_enc[st__ as usize..],
                                                nw__,
                                                s__,
                                                if b__ < SBMAX_l as i32 {
                                                    hc.bm[b__ as usize]
                                                } else {
                                                    99
                                                },
                                                &mut eb__,
                                            );
                                            noise_b[b__ as usize] = nb__;
                                            eq_b[b__ as usize] = eb__;
                                            dist_b[b__ as usize] = fq_dist_fast(
                                                u.p_lo_b[b__ as usize],
                                                u.p_hi_b[b__ as usize],
                                                u.wxa[b__ as usize],
                                                fq_eff_noise_m(
                                                    gfc,
                                                    nb__,
                                                    eb__,
                                                    u.en[b__ as usize],
                                                    u.sqrt_en[b__ as usize],
                                                    u.env_beta[b__ as usize],
                                                ),
                                                u.inv_xmin[b__ as usize],
                                            );
                                            pen_b[b__ as usize] = if has_pen[b__ as usize] != 0 {
                                                fq_hole_pen_fast(
                                                    u.kn[b__ as usize],
                                                    fp.hole_p,
                                                    u.hole_scale,
                                                    u.hole_floor,
                                                    eb__,
                                                    u.en[b__ as usize],
                                                    u.inv_en[b__ as usize],
                                                )
                                            } else {
                                                0.0f32
                                            };
                                            if b__ < SBMAX_l as i32 {
                                                bc.noise[b__ as usize] = nb__;
                                                bc.eq[b__ as usize] = eb__;
                                                bc.dist[b__ as usize] = dist_b[b__ as usize];
                                                bc.pen[b__ as usize] = pen_b[b__ as usize];
                                                bc.valid_mask |= 1u32 << b__;
                                            }
                                        }
                                        band_ready |= 1u64 << b__;
                                    }
                                }};
                            }
                            /* 4a: pull big_values down into count1 by clamping stray >1s in high bands */
                            if bigv_now > 0 && b_of[(bigv_now - 1) as usize] >= 0 {
                                let b_last: i32 = b_of[(bigv_now - 1) as usize];
                                let mut b_try: i32 = b_last;
                                while b_try >= Max(0, b_last - 5) {
                                    let rs: i32 = u.start[b_try as usize];
                                    let mut cnt: i32 = 0;
                                    let mut mxv: i32 = 0;
                                    let mut saved_idx = [0i32; 12];
                                    let mut saved_val = [0i32; 12];
                                    if b_try < SBMAX_l as i32
                                        && b_try < b_last
                                        && hc.bm[b_try as usize] > 3
                                    {
                                        break;
                                    }
                                    i = rs;
                                    while i < bigv_now {
                                        if gi.quant.l3_enc[i as usize] > 1 {
                                            if gi.quant.l3_enc[i as usize] > mxv {
                                                mxv = gi.quant.l3_enc[i as usize];
                                            }
                                            if cnt < 12 {
                                                saved_idx[cnt as usize] = i;
                                                saved_val[cnt as usize] =
                                                    gi.quant.l3_enc[i as usize];
                                            }
                                            cnt += 1;
                                        }
                                        i += 1;
                                    }
                                    if cnt == 0 || cnt > 10 || mxv > 3 {
                                        break;
                                    }
                                    {
                                        let mut dD: f32 = 0.0;
                                        let mut dpen: f32 = 0.0;
                                        let mut tnoise = [0.0f32; SFBMAX];
                                        let mut teq = [0.0f32; SFBMAX];
                                        let mut tdist = [0.0f32; SFBMAX];
                                        let mut tpen = [0.0f32; SFBMAX];
                                        let mut ci: i32;
                                        let thuff: i32;
                                        let new_ub: i32;
                                        let new_tot: i32;
                                        let new_sh: i32;
                                        let new_r: i32;
                                        let mut sb: i32;
                                        let mut cc: i32;
                                        let mut dirty: u32 = 0;
                                        let mut copied: u32 = 0;
                                        let mut saved_bm = [0i32; SBMAX_l];
                                        let saved_have: i32 = hc.have_cls;
                                        let mut saved_bacc = [[0u64; SBMAX_l]; 7];
                                        ci = 0;
                                        while ci < cnt {
                                            let idx: i32 = saved_idx[ci as usize];
                                            let bb: i32 = b_of[idx as usize];
                                            let ax: f32 = gi.granule.xr[idx as usize].abs();
                                            let qold_v: f32;
                                            let qnew_v: f32;
                                            let nn: f32;
                                            let ne: f32;
                                            let nd: f32;
                                            let np: f32;
                                            fq_ensure_p4_band!(bb);
                                            if ((copied >> bb) & 1u32) == 0 {
                                                tnoise[bb as usize] = noise_b[bb as usize];
                                                teq[bb as usize] = eq_b[bb as usize];
                                                tdist[bb as usize] = dist_b[bb as usize];
                                                tpen[bb as usize] = pen_b[bb as usize];
                                                copied |= 1u32 << bb;
                                            }
                                            qold_v = pow_[gi.quant.l3_enc[idx as usize] as usize]
                                                * step_b[bb as usize];
                                            qnew_v = pow_[1] * step_b[bb as usize];
                                            nn = Max(
                                                0.0f32,
                                                tnoise[bb as usize] + (ax - qnew_v) * (ax - qnew_v)
                                                    - (ax - qold_v) * (ax - qold_v),
                                            );
                                            ne = Max(
                                                0.0f32,
                                                teq[bb as usize] + qnew_v * qnew_v
                                                    - qold_v * qold_v,
                                            );
                                            nd = fq_dist_fast(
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
                                            np = if has_pen[bb as usize] != 0 {
                                                fq_hole_pen_fast(
                                                    u.kn[bb as usize],
                                                    fp.hole_p,
                                                    u.hole_scale,
                                                    u.hole_floor,
                                                    ne,
                                                    u.en[bb as usize],
                                                    u.inv_en[bb as usize],
                                                )
                                            } else {
                                                0.0f32
                                            };
                                            dD += nd - tdist[bb as usize];
                                            dpen += np - tpen[bb as usize];
                                            tnoise[bb as usize] = nn;
                                            teq[bb as usize] = ne;
                                            tdist[bb as usize] = nd;
                                            tpen[bb as usize] = np;
                                            gi.quant.l3_enc[idx as usize] = 1;
                                            if bb < SBMAX_l as i32 {
                                                dirty |= 1u32 << bb;
                                            }
                                            ci += 1;
                                        }
                                        {
                                            let nh_lim: i32 = fq_max_win_huff_bits(
                                                vfut,
                                                r0,
                                                rcap,
                                                mean_bits,
                                                cur_V,
                                                dD + lam_pen * dpen,
                                                cur_bits,
                                                u_bits[gr as usize][ch as usize],
                                                gi.quant.part2_length,
                                            );
                                            let req_save: i32 = (u_bits[gr as usize][ch as usize]
                                                - gi.quant.part2_length)
                                                - nh_lim;
                                            if nh_lim >= 0
                                                && req_save <= cnt * 6 + ((bigv_now - rs) >> 1) + 8
                                                && dD + lam_pen * dpen
                                                    < lam_use
                                                        * (cnt * 12 + (bigv_now - rs) * 3) as f32
                                            {
                                                sb = 0;
                                                while sb < SBMAX_l as i32 {
                                                    if ((dirty >> sb) & 1) != 0 {
                                                        saved_bm[sb as usize] = hc.bm[sb as usize];
                                                        cc = 0;
                                                        while cc < 7 {
                                                            saved_bacc[cc as usize][sb as usize] =
                                                                hc.bacc[cc as usize][sb as usize];
                                                            cc += 1;
                                                        }
                                                        fq_hcache_update_band(
                                                            &mut *hc,
                                                            &gi.quant.l3_enc,
                                                            sfb_l,
                                                            sb,
                                                        );
                                                    }
                                                    sb += 1;
                                                }
                                                thuff = fq_huff_bits_cached_lim(
                                                    gfc,
                                                    gi,
                                                    &mut *hc,
                                                    None,
                                                    nh_lim + 1,
                                                );
                                                if thuff <= nh_lim {
                                                    new_ub = thuff + gi.quant.part2_length;
                                                    new_tot = cur_bits
                                                        - u_bits[gr as usize][ch as usize]
                                                        + new_ub;
                                                    new_sh = if mean_bits >= new_tot {
                                                        (mean_bits - new_tot) / 8
                                                    } else {
                                                        -((new_tot - mean_bits + 7) / 8)
                                                    };
                                                    new_r = r0 + new_sh;
                                                    if new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0
                                                    {
                                                        let new_V: f32 = vfut[(if new_r > rcap {
                                                            rcap
                                                        } else {
                                                            new_r
                                                        })
                                                            as usize];
                                                        if dD + lam_pen * dpen + (new_V - cur_V)
                                                            < -1e-6f32
                                                        {
                                                            cur_D += dD;
                                                            cur_bits = new_tot;
                                                            cur_r = new_r;
                                                            cur_V = new_V;
                                                            u_bits[gr as usize][ch as usize] =
                                                                new_ub;
                                                            sb = 0;
                                                            while sb < u.nb {
                                                                if ((copied >> sb) & 1u32) != 0 {
                                                                    noise_b[sb as usize] =
                                                                        tnoise[sb as usize];
                                                                    eq_b[sb as usize] =
                                                                        teq[sb as usize];
                                                                    dist_b[sb as usize] =
                                                                        tdist[sb as usize];
                                                                    pen_b[sb as usize] =
                                                                        tpen[sb as usize];
                                                                    if sb < SBMAX_l as i32 {
                                                                        bc.noise[sb as usize] =
                                                                            tnoise[sb as usize];
                                                                        bc.eq[sb as usize] =
                                                                            teq[sb as usize];
                                                                        bc.dist[sb as usize] =
                                                                            tdist[sb as usize];
                                                                        bc.pen[sb as usize] =
                                                                            tpen[sb as usize];
                                                                        bc.valid_mask |= 1u32 << sb;
                                                                    }
                                                                }
                                                                sb += 1;
                                                            }
                                                            fq_huff_bits_cached(
                                                                gfc,
                                                                gi,
                                                                &mut *hc,
                                                                Some(&mut *lo),
                                                            );
                                                            bigv_now = lo.bigv;
                                                            b_try -= 1;
                                                            continue;
                                                        }
                                                    }
                                                }
                                                ci = 0;
                                                while ci < cnt {
                                                    gi.quant.l3_enc
                                                        [saved_idx[ci as usize] as usize] =
                                                        saved_val[ci as usize];
                                                    ci += 1;
                                                }
                                                sb = 0;
                                                while sb < SBMAX_l as i32 {
                                                    if ((dirty >> sb) & 1) != 0 {
                                                        hc.bm[sb as usize] = saved_bm[sb as usize];
                                                        cc = 0;
                                                        while cc < 7 {
                                                            if ((saved_have >> cc) & 1) != 0 {
                                                                hc.bacc[cc as usize][sb as usize] =
                                                                    saved_bacc[cc as usize]
                                                                        [sb as usize];
                                                            } else if ((hc.have_cls >> cc) & 1) != 0
                                                            {
                                                                hc.bacc[cc as usize][sb as usize] =
                                                                    if cc == 6
                                                                        || saved_bm[sb as usize]
                                                                            <= t.fq_hcmax
                                                                                [cc as usize]
                                                                    {
                                                                        fq_hpairs(
                                                                            &gi.quant.l3_enc,
                                                                            sfb_l[sb as usize],
                                                                            sfb_l
                                                                                [(sb + 1) as usize],
                                                                            cc,
                                                                        )
                                                                    } else {
                                                                        0
                                                                    };
                                                            }
                                                            cc += 1;
                                                        }
                                                    }
                                                    sb += 1;
                                                }
                                            } else {
                                                ci = 0;
                                                while ci < cnt {
                                                    gi.quant.l3_enc
                                                        [saved_idx[ci as usize] as usize] =
                                                        saved_val[ci as usize];
                                                    ci += 1;
                                                }
                                            }
                                        }
                                    }
                                    b_try -= 1;
                                }
                            }
                            /* 4b: region max-value outlier clamping omitted (0.3% accept rate, superseded by Pass 1 RDOQ) */
                            if false {
                                let cliffs: [i32; 6] = [15, 7, 5, 3, 2, 1];
                                let mut bounds = [0i32; 4];
                                bounds[0] = 0;
                                bounds[1] = Min(lo.r0_end, bigv_now);
                                bounds[2] = Min(lo.r1_end, bigv_now);
                                bounds[3] = bigv_now;
                                for reg in 0..3i32 {
                                    let rs: i32 = bounds[reg as usize];
                                    let re: i32 = bounds[(reg + 1) as usize];
                                    let mut mxr: i32 = 0;
                                    let mut cap: i32 = 0;
                                    let mut k: i32;
                                    if re <= rs {
                                        continue;
                                    }
                                    {
                                        let mut sb_r: i32 = 0;
                                        while sb_r < SBMAX_l as i32 && sfb_l[sb_r as usize] < rs {
                                            sb_r += 1;
                                        }
                                        if sb_r < SBMAX_l as i32 && sfb_l[sb_r as usize] == rs {
                                            while sb_r < SBMAX_l as i32
                                                && sfb_l[(sb_r + 1) as usize] <= re
                                            {
                                                if hc.bm[sb_r as usize] > mxr {
                                                    mxr = hc.bm[sb_r as usize];
                                                }
                                                sb_r += 1;
                                            }
                                            i = if sb_r < SBMAX_l as i32 {
                                                sfb_l[sb_r as usize]
                                            } else {
                                                re
                                            };
                                            while i < re {
                                                if gi.quant.l3_enc[i as usize] > mxr {
                                                    mxr = gi.quant.l3_enc[i as usize];
                                                }
                                                i += 1;
                                            }
                                        } else {
                                            i = rs;
                                            while i < re {
                                                if gi.quant.l3_enc[i as usize] > mxr {
                                                    mxr = gi.quant.l3_enc[i as usize];
                                                }
                                                i += 1;
                                            }
                                        }
                                    }
                                    k = 0;
                                    while k < 6 {
                                        if cliffs[k as usize] < mxr {
                                            cap = cliffs[k as usize];
                                            break;
                                        }
                                        k += 1;
                                    }
                                    if cap == 0 || mxr > cap + 3 {
                                        continue;
                                    }
                                    {
                                        let mut cnt: i32 = 0;
                                        let mut saved_idx = [0i32; 8];
                                        let mut saved_val = [0i32; 8];
                                        i = rs;
                                        while i < re {
                                            if gi.quant.l3_enc[i as usize] > cap {
                                                if cnt < 8 {
                                                    saved_idx[cnt as usize] = i;
                                                    saved_val[cnt as usize] =
                                                        gi.quant.l3_enc[i as usize];
                                                }
                                                cnt += 1;
                                            }
                                            i += 1;
                                        }
                                        if cnt >= 1 && cnt <= 6 {
                                            let mut dD: f32 = 0.0;
                                            let mut dpen: f32 = 0.0;
                                            let mut tnoise = [0.0f32; SFBMAX];
                                            let mut teq = [0.0f32; SFBMAX];
                                            let mut tdist = [0.0f32; SFBMAX];
                                            let mut tpen = [0.0f32; SFBMAX];
                                            let mut ci: i32;
                                            let thuff: i32;
                                            let new_ub: i32;
                                            let new_tot: i32;
                                            let new_sh: i32;
                                            let new_r: i32;
                                            let mut sb: i32;
                                            let mut cc: i32;
                                            let mut dirty: u32 = 0;
                                            let mut copied: u32 = 0;
                                            let mut saved_bm = [0i32; SBMAX_l];
                                            let saved_have: i32 = hc.have_cls;
                                            let mut saved_bacc = [[0u64; SBMAX_l]; 7];
                                            ci = 0;
                                            while ci < cnt {
                                                let idx: i32 = saved_idx[ci as usize];
                                                let bb: i32 = b_of[idx as usize];
                                                let ax: f32 = gi.granule.xr[idx as usize].abs();
                                                let qold_v: f32;
                                                let qnew_v: f32;
                                                let nn: f32;
                                                let ne: f32;
                                                let nd: f32;
                                                let np: f32;
                                                fq_ensure_p4_band!(bb);
                                                if ((copied >> bb) & 1u32) == 0 {
                                                    tnoise[bb as usize] = noise_b[bb as usize];
                                                    teq[bb as usize] = eq_b[bb as usize];
                                                    tdist[bb as usize] = dist_b[bb as usize];
                                                    tpen[bb as usize] = pen_b[bb as usize];
                                                    copied |= 1u32 << bb;
                                                }
                                                qold_v = pow_
                                                    [gi.quant.l3_enc[idx as usize] as usize]
                                                    * step_b[bb as usize];
                                                qnew_v = pow_[cap as usize] * step_b[bb as usize];
                                                nn = Max(
                                                    0.0f32,
                                                    tnoise[bb as usize]
                                                        + (ax - qnew_v) * (ax - qnew_v)
                                                        - (ax - qold_v) * (ax - qold_v),
                                                );
                                                ne = Max(
                                                    0.0f32,
                                                    teq[bb as usize] + qnew_v * qnew_v
                                                        - qold_v * qold_v,
                                                );
                                                nd = fq_dist_fast(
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
                                                np = if has_pen[bb as usize] != 0 {
                                                    fq_hole_pen_fast(
                                                        u.kn[bb as usize],
                                                        fp.hole_p,
                                                        u.hole_scale,
                                                        u.hole_floor,
                                                        ne,
                                                        u.en[bb as usize],
                                                        u.inv_en[bb as usize],
                                                    )
                                                } else {
                                                    0.0f32
                                                };
                                                dD += nd - tdist[bb as usize];
                                                dpen += np - tpen[bb as usize];
                                                tnoise[bb as usize] = nn;
                                                teq[bb as usize] = ne;
                                                tdist[bb as usize] = nd;
                                                tpen[bb as usize] = np;
                                                gi.quant.l3_enc[idx as usize] = cap;
                                                if bb < SBMAX_l as i32 {
                                                    dirty |= 1u32 << bb;
                                                }
                                                ci += 1;
                                            }
                                            {
                                                let nh_lim: i32 = fq_max_win_huff_bits(
                                                    vfut,
                                                    r0,
                                                    rcap,
                                                    mean_bits,
                                                    cur_V,
                                                    dD + lam_pen * dpen,
                                                    cur_bits,
                                                    u_bits[gr as usize][ch as usize],
                                                    gi.quant.part2_length,
                                                );
                                                let req_save: i32 = (u_bits[gr as usize]
                                                    [ch as usize]
                                                    - gi.quant.part2_length)
                                                    - nh_lim;
                                                let mut pass_4b: i32 = if nh_lim >= 0
                                                    && req_save <= cnt * 8 + (re - rs)
                                                    && dD + lam_pen * dpen
                                                        < lam_use
                                                            * (cnt * 12 + (re - rs) * 3) as f32
                                                {
                                                    1
                                                } else {
                                                    0
                                                };
                                                if pass_4b != 0 && req_save > 6 {
                                                    /* Fast exact region-level bit-saving screen BEFORE mutating hc or running full r0/r1 search */
                                                    let oc: i32 = if mxr > 15 {
                                                        6
                                                    } else {
                                                        t.fq_hclass[mxr as usize] as i32
                                                    };
                                                    let nc: i32 = if cap > 15 {
                                                        6
                                                    } else {
                                                        t.fq_hclass[cap as usize] as i32
                                                    };
                                                    let na_r: u64 =
                                                        fq_hpairs(&gi.quant.l3_enc, rs, re, nc);
                                                    let oa_r: u64;
                                                    let old_rb: i32;
                                                    let new_rb: i32;
                                                    if nc < 6 {
                                                        let b0: i32 = (na_r & FQ_HMASK) as i32;
                                                        let b1: i32 =
                                                            ((na_r >> 21) & FQ_HMASK) as i32;
                                                        let b2: i32 = (na_r >> 42) as i32;
                                                        new_rb = Min(Min(b0, b1), b2);
                                                    } else {
                                                        let (t1, t2) =
                                                            super::fq_esc_tables(cap - 15);
                                                        let nesc: i32 = (na_r >> 42) as i32;
                                                        let b1: i32 = (na_r & FQ_HMASK) as i32
                                                            + nesc * ht[t1 as usize].xlen as i32;
                                                        let b2: i32 = ((na_r >> 21) & FQ_HMASK)
                                                            as i32
                                                            + nesc * ht[t2 as usize].xlen as i32;
                                                        new_rb = if b1 > b2 { b2 } else { b1 };
                                                    }
                                                    /* Reconstruct old region bits quickly via exact hc->bacc when available, else single fq_hpairs */
                                                    {
                                                        let mut sb_s: i32 = 0;
                                                        while sb_s < SBMAX_l as i32
                                                            && sfb_l[sb_s as usize] < rs
                                                        {
                                                            sb_s += 1;
                                                        }
                                                        if sb_s < SBMAX_l as i32
                                                            && sfb_l[sb_s as usize] == rs
                                                            && ((hc.have_cls >> oc) & 1) != 0
                                                        {
                                                            let mut oa: u64 = 0;
                                                            while sb_s < SBMAX_l as i32
                                                                && sfb_l[(sb_s + 1) as usize] <= re
                                                            {
                                                                oa += hc.bacc[oc as usize]
                                                                    [sb_s as usize];
                                                                sb_s += 1;
                                                            }
                                                            if sb_s < SBMAX_l as i32
                                                                && sfb_l[sb_s as usize] < re
                                                            {
                                                                ci = 0;
                                                                while ci < cnt {
                                                                    gi.quant.l3_enc[saved_idx
                                                                        [ci as usize]
                                                                        as usize] =
                                                                        saved_val[ci as usize];
                                                                    ci += 1;
                                                                }
                                                                oa += fq_hpairs(
                                                                    &gi.quant.l3_enc,
                                                                    sfb_l[sb_s as usize],
                                                                    re,
                                                                    oc,
                                                                );
                                                                ci = 0;
                                                                while ci < cnt {
                                                                    gi.quant.l3_enc[saved_idx
                                                                        [ci as usize]
                                                                        as usize] = cap;
                                                                    ci += 1;
                                                                }
                                                            }
                                                            oa_r = oa;
                                                        } else {
                                                            ci = 0;
                                                            while ci < cnt {
                                                                gi.quant.l3_enc[saved_idx
                                                                    [ci as usize]
                                                                    as usize] =
                                                                    saved_val[ci as usize];
                                                                ci += 1;
                                                            }
                                                            oa_r = fq_hpairs(
                                                                &gi.quant.l3_enc,
                                                                rs,
                                                                re,
                                                                oc,
                                                            );
                                                            ci = 0;
                                                            while ci < cnt {
                                                                gi.quant.l3_enc[saved_idx
                                                                    [ci as usize]
                                                                    as usize] = cap;
                                                                ci += 1;
                                                            }
                                                        }
                                                    }
                                                    if oc < 6 {
                                                        let b0: i32 = (oa_r & FQ_HMASK) as i32;
                                                        let b1: i32 =
                                                            ((oa_r >> 21) & FQ_HMASK) as i32;
                                                        let b2: i32 = (oa_r >> 42) as i32;
                                                        old_rb = Min(Min(b0, b1), b2);
                                                    } else {
                                                        let (t1, t2) =
                                                            super::fq_esc_tables(mxr - 15);
                                                        let nesc: i32 = (oa_r >> 42) as i32;
                                                        let b1: i32 = (oa_r & FQ_HMASK) as i32
                                                            + nesc * ht[t1 as usize].xlen as i32;
                                                        let b2: i32 = ((oa_r >> 21) & FQ_HMASK)
                                                            as i32
                                                            + nesc * ht[t2 as usize].xlen as i32;
                                                        old_rb = if b1 > b2 { b2 } else { b1 };
                                                    }
                                                    if (old_rb - new_rb) + 6 < req_save {
                                                        pass_4b = 0;
                                                    }
                                                }
                                                if pass_4b != 0 {
                                                    sb = 0;
                                                    while sb < SBMAX_l as i32 {
                                                        if ((dirty >> sb) & 1) != 0 {
                                                            saved_bm[sb as usize] =
                                                                hc.bm[sb as usize];
                                                            cc = 0;
                                                            while cc < 7 {
                                                                saved_bacc[cc as usize]
                                                                    [sb as usize] = hc.bacc
                                                                    [cc as usize]
                                                                    [sb as usize];
                                                                cc += 1;
                                                            }
                                                            fq_hcache_update_band(
                                                                &mut *hc,
                                                                &gi.quant.l3_enc,
                                                                sfb_l,
                                                                sb,
                                                            );
                                                        }
                                                        sb += 1;
                                                    }
                                                    thuff = fq_huff_bits_cached_lim(
                                                        gfc,
                                                        gi,
                                                        &mut *hc,
                                                        None,
                                                        nh_lim + 1,
                                                    );
                                                    if thuff <= nh_lim {
                                                        new_ub = thuff + gi.quant.part2_length;
                                                        new_tot = cur_bits
                                                            - u_bits[gr as usize][ch as usize]
                                                            + new_ub;
                                                        new_sh = if mean_bits >= new_tot {
                                                            (mean_bits - new_tot) / 8
                                                        } else {
                                                            -((new_tot - mean_bits + 7) / 8)
                                                        };
                                                        new_r = r0 + new_sh;
                                                        if new_ub <= MAX_BITS_PER_CHANNEL
                                                            && new_r >= 0
                                                        {
                                                            let new_V: f32 = vfut[(if new_r > rcap {
                                                                rcap
                                                            } else {
                                                                new_r
                                                            })
                                                                as usize];
                                                            if dD + lam_pen * dpen + (new_V - cur_V)
                                                                < -1e-6f32
                                                            {
                                                                cur_D += dD;
                                                                cur_bits = new_tot;
                                                                cur_r = new_r;
                                                                cur_V = new_V;
                                                                u_bits[gr as usize][ch as usize] =
                                                                    new_ub;
                                                                sb = 0;
                                                                while sb < u.nb {
                                                                    if ((copied >> sb) & 1u32) != 0
                                                                    {
                                                                        noise_b[sb as usize] =
                                                                            tnoise[sb as usize];
                                                                        eq_b[sb as usize] =
                                                                            teq[sb as usize];
                                                                        dist_b[sb as usize] =
                                                                            tdist[sb as usize];
                                                                        pen_b[sb as usize] =
                                                                            tpen[sb as usize];
                                                                        if sb < SBMAX_l as i32 {
                                                                            bc.noise[sb as usize] =
                                                                                tnoise[sb as usize];
                                                                            bc.eq[sb as usize] =
                                                                                teq[sb as usize];
                                                                            bc.dist[sb as usize] =
                                                                                tdist[sb as usize];
                                                                            bc.pen[sb as usize] =
                                                                                tpen[sb as usize];
                                                                            bc.valid_mask |=
                                                                                1u32 << sb;
                                                                        }
                                                                    }
                                                                    sb += 1;
                                                                }
                                                                fq_huff_bits_cached(
                                                                    gfc,
                                                                    gi,
                                                                    &mut *hc,
                                                                    Some(&mut *lo),
                                                                );
                                                                continue;
                                                            }
                                                        }
                                                    }
                                                    ci = 0;
                                                    while ci < cnt {
                                                        gi.quant.l3_enc
                                                            [saved_idx[ci as usize] as usize] =
                                                            saved_val[ci as usize];
                                                        ci += 1;
                                                    }
                                                    sb = 0;
                                                    while sb < SBMAX_l as i32 {
                                                        if ((dirty >> sb) & 1) != 0 {
                                                            hc.bm[sb as usize] =
                                                                saved_bm[sb as usize];
                                                            cc = 0;
                                                            while cc < 7 {
                                                                if ((saved_have >> cc) & 1) != 0 {
                                                                    hc.bacc[cc as usize]
                                                                        [sb as usize] = saved_bacc
                                                                        [cc as usize]
                                                                        [sb as usize];
                                                                } else if ((hc.have_cls >> cc) & 1)
                                                                    != 0
                                                                {
                                                                    hc.bacc[cc as usize]
                                                                        [sb as usize] = if cc == 6
                                                                        || saved_bm[sb as usize]
                                                                            <= t.fq_hcmax
                                                                                [cc as usize]
                                                                    {
                                                                        fq_hpairs(
                                                                            &gi.quant.l3_enc,
                                                                            sfb_l[sb as usize],
                                                                            sfb_l
                                                                                [(sb + 1) as usize],
                                                                            cc,
                                                                        )
                                                                    } else {
                                                                        0
                                                                    };
                                                                }
                                                                cc += 1;
                                                            }
                                                        }
                                                        sb += 1;
                                                    }
                                                } else {
                                                    ci = 0;
                                                    while ci < cnt {
                                                        gi.quant.l3_enc
                                                            [saved_idx[ci as usize] as usize] =
                                                            saved_val[ci as usize];
                                                        ci += 1;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        gr += 1;
                    }
                    ch += 1;
                }
            }
            pass_p = 0;
            while pass_p < Min(fp.sf_polish, 1) {
                /* 1 pass converges within noise floor */
                let mut any_imp: i32 = 0;
                for ch in 0..cfg.channels_out {
                    for gr in 0..cfg.mode_gr {
                        let ui = (gr * 2 + ch) as usize;
                        let gi = &mut tt[gr as usize][ch as usize];
                        let u = &units[ui];
                        let mult: i32 = 2 << gi.quant.scalefac_scale;
                        let cap1: i32 =
                            fq_cap1[fq_slen1[gi.quant.scalefac_compress as usize] as usize];
                        let cap2: i32 =
                            fq_cap2[fq_slen2[gi.quant.scalefac_compress as usize] as usize];
                        let hc = &mut hc_u[gr as usize][ch as usize];
                        let lo_cur = &mut lo_u[gr as usize][ch as usize];
                        let bc_cur = &mut bc_u[gr as usize][ch as usize];
                        if u.active == 0
                            || gi.granule.block_type != NORM_TYPE
                            || (ch == 1
                                && mode_ext == MpegChannelMode::MPG_MD_MS_LR as i32
                                && lo_cur.bigv < 32)
                        {
                            continue;
                        }
                        for b in 0..u.nsf {
                            let cl: i32 = if b < 6 {
                                0
                            } else if b < 11 {
                                1
                            } else if b < 16 {
                                2
                            } else {
                                3
                            };
                            let cap: i32 = if b < 11 { cap1 } else { cap2 };
                            let sf_old: i32 = gi.quant.scalefac[b as usize];
                            let n: i32 = gi.granule.width[b as usize];
                            let st_b: i32 = u.start[b as usize];
                            let mut ax_b = [0.0f32; SAMPLES_PER_GRANULE];
                            let mut saved_ix = [0i32; SAMPLES_PER_GRANULE];
                            let mut s_old: i32 = gi.quant.global_gain
                                - mult
                                    * (sf_old
                                        + if gi.quant.preflag != 0 {
                                            pretab[b as usize]
                                        } else {
                                            0
                                        });
                            let mut eq_old: f32 = 0.0;
                            let mut n_old: f32 = 0.0;
                            let mut d_old: f32 = 0.0f32;
                            let mut p_old: f32 = 0.0f32;
                            let has_pen_b: i32 = if u.kappa_u > 0.0f32
                                && u.n_eff[b as usize] > 0
                                && u.en[b as usize] > u.xmin[b as usize]
                            {
                                1
                            } else {
                                0
                            };
                            let k_old: i32;
                            let mut old_ready: i32 = 0;
                            let mut ax_ready: i32 = 0;
                            let mut sv_ready: i32 = 0;
                            let mut fb_old: f32;
                            if ((share[ch as usize] >> cl) & 1) != 0
                                || cap == 0
                                || u.mxp[b as usize] == 0.0f32
                            {
                                continue;
                            }
                            if s_old < -FQ_SOFF {
                                s_old = -FQ_SOFF;
                            }
                            if s_old >= 300 {
                                s_old = 299;
                            }
                            k_old = u.szero[b as usize] - s_old;
                            fb_old = if k_old <= 0 {
                                0.0f32
                            } else if k_old < u.kmax[b as usize] {
                                u.fb[0][b as usize][k_old as usize]
                            } else {
                                -1.0f32
                            };
                            for dsf in [-1i32, 1] {
                                let sf_new: i32 = sf_old + dsf;
                                let s_new: i32;
                                let k_new: i32;
                                let mut mx: i32 = 0;
                                let mut nh: i32 = 0;
                                let mut nh_lim: i32 = 0;
                                let new_ub: i32;
                                let new_tot: i32;
                                let new_sh: i32;
                                let new_r: i32;
                                let mut cc: i32;
                                let mut saved_bm_b: i32 = 0;
                                let mut saved_have: i32 = 0;
                                let mut from_tbl: i32 = 0;
                                let mut saved_bacc_b = [0u64; 7];
                                let mut eq_new: f32 = 0.0;
                                let mut n_new: f32 = 0.0;
                                let mut d_new: f32 = 0.0;
                                let mut p_new: f32 = 0.0;
                                let mut fb_new: f32 = 0.0f32;
                                let new_V: f32;
                                let delta: f32;
                                let d_dp: f32;
                                if sf_new < 0 || sf_new > cap {
                                    continue;
                                }
                                s_new = gi.quant.global_gain
                                    - mult
                                        * (sf_new
                                            + if gi.quant.preflag != 0 {
                                                pretab[b as usize]
                                            } else {
                                                0
                                            });
                                if s_new < -FQ_SOFF || s_new >= 300 {
                                    continue;
                                }
                                if u.mxp[b as usize] * t.fq_istep[(s_new + FQ_SOFF) as usize]
                                    > 8190.0f32
                                {
                                    continue;
                                }
                                k_new = u.szero[b as usize] - s_new;
                                if k_new <= 0 && hc.bm[b as usize] == 0 {
                                    continue;
                                }
                                if old_ready == 0 {
                                    if hc.bm[b as usize] == 0 {
                                        d_old = u.dz[b as usize];
                                        p_old = if has_pen_b != 0 {
                                            u.pz[b as usize]
                                        } else {
                                            0.0f32
                                        };
                                    } else if b < SBMAX_l as i32
                                        && ((bc_cur.valid_mask >> b) & 1u32) != 0
                                    {
                                        d_old = bc_cur.dist[b as usize];
                                        p_old = bc_cur.pen[b as usize];
                                    } else {
                                        let mut ii_b: i32 = 0;
                                        while ii_b < n {
                                            ax_b[ii_b as usize] =
                                                gi.granule.xr[(st_b + ii_b) as usize].abs();
                                            ii_b += 1;
                                        }
                                        ax_ready = 1;
                                        n_old = fq_noise_band_ax_mx(
                                            &ax_b,
                                            &gi.quant.l3_enc[st_b as usize..],
                                            n,
                                            s_old,
                                            hc.bm[b as usize],
                                            &mut eq_old,
                                        );
                                        d_old = fq_dist_fast(
                                            u.p_lo_b[b as usize],
                                            u.p_hi_b[b as usize],
                                            u.wxa[b as usize],
                                            fq_eff_noise_m(
                                                gfc,
                                                n_old,
                                                eq_old,
                                                u.en[b as usize],
                                                u.sqrt_en[b as usize],
                                                u.env_beta[b as usize],
                                            ),
                                            u.inv_xmin[b as usize],
                                        );
                                        p_old = if has_pen_b != 0 {
                                            fq_hole_pen_fast(
                                                u.kn[b as usize],
                                                fp.hole_p,
                                                u.hole_scale,
                                                u.hole_floor,
                                                eq_old,
                                                u.en[b as usize],
                                                u.inv_en[b as usize],
                                            )
                                        } else {
                                            0.0f32
                                        };
                                    }
                                    old_ready = 1;
                                }
                                if k_new < u.kmax[b as usize] {
                                    /* O(1) exact table lookup + Vfut/fb pre-screen BEFORE quantizing! */
                                    d_new = if k_new <= 0 {
                                        u.dz[b as usize]
                                    } else {
                                        u.dist[0][b as usize][k_new as usize]
                                    };
                                    fb_new = if k_new <= 0 {
                                        0.0f32
                                    } else {
                                        u.fb[0][b as usize][k_new as usize]
                                    };
                                    p_new = if has_pen_b != 0 {
                                        if k_new <= 0 {
                                            u.pz[b as usize]
                                        } else {
                                            u.fbp[0][b as usize][k_new as usize] - fb_new
                                        }
                                    } else {
                                        0.0f32
                                    };
                                    d_dp = (d_new - d_old) + lam_pen * (p_new - p_old);
                                    nh_lim = fq_max_win_huff_bits(
                                        vfut,
                                        r0,
                                        rcap,
                                        mean_bits,
                                        cur_V,
                                        d_dp,
                                        cur_bits,
                                        u_bits[gr as usize][ch as usize],
                                        gi.quant.part2_length,
                                    );
                                    if nh_lim < 0 {
                                        continue;
                                    }
                                    if fb_old >= 0.0f32 {
                                        let cur_nh: i32 = u_bits[gr as usize][ch as usize]
                                            - gi.quant.part2_length;
                                        if (fb_new - fb_old) as i32 - 3 > nh_lim - cur_nh {
                                            continue;
                                        }
                                    }
                                    if sv_ready == 0 {
                                        saved_ix[..n as usize].copy_from_slice(
                                            &gi.quant.l3_enc[st_b as usize..(st_b + n) as usize],
                                        );
                                        sv_ready = 1;
                                    }
                                    if k_new <= 0 {
                                        gi.quant.l3_enc[st_b as usize..(st_b + n) as usize].fill(0);
                                        mx = 0;
                                    } else {
                                        mx = fq_quant_band_fits(
                                            &xrpow[gr as usize][ch as usize][st_b as usize..],
                                            n,
                                            s_new,
                                            &mut gi.quant.l3_enc[st_b as usize..],
                                        );
                                    }
                                    if gi.quant.l3_enc[st_b as usize..(st_b + n) as usize]
                                        == saved_ix[..n as usize]
                                    {
                                        continue;
                                    }
                                    from_tbl = 1;
                                } else {
                                    if ax_ready == 0 {
                                        let mut ii_b: i32 = 0;
                                        while ii_b < n {
                                            ax_b[ii_b as usize] =
                                                gi.granule.xr[(st_b + ii_b) as usize].abs();
                                            ii_b += 1;
                                        }
                                        ax_ready = 1;
                                    }
                                    if sv_ready == 0 {
                                        saved_ix[..n as usize].copy_from_slice(
                                            &gi.quant.l3_enc[st_b as usize..(st_b + n) as usize],
                                        );
                                        sv_ready = 1;
                                    }
                                    mx = fq_quant_noise_fits(
                                        &xrpow[gr as usize][ch as usize][st_b as usize..],
                                        &ax_b,
                                        n,
                                        s_new,
                                        u.mxp[b as usize],
                                        &mut gi.quant.l3_enc[st_b as usize..],
                                        &mut n_new,
                                        &mut eq_new,
                                    );
                                    if gi.quant.l3_enc[st_b as usize..(st_b + n) as usize]
                                        == saved_ix[..n as usize]
                                    {
                                        continue;
                                    }
                                    d_new = fq_dist_fast(
                                        u.p_lo_b[b as usize],
                                        u.p_hi_b[b as usize],
                                        u.wxa[b as usize],
                                        fq_eff_noise_m(
                                            gfc,
                                            n_new,
                                            eq_new,
                                            u.en[b as usize],
                                            u.sqrt_en[b as usize],
                                            u.env_beta[b as usize],
                                        ),
                                        u.inv_xmin[b as usize],
                                    );
                                    p_new = if has_pen_b != 0 {
                                        fq_hole_pen_fast(
                                            u.kn[b as usize],
                                            fp.hole_p,
                                            u.hole_scale,
                                            u.hole_floor,
                                            eq_new,
                                            u.en[b as usize],
                                            u.inv_en[b as usize],
                                        )
                                    } else {
                                        0.0f32
                                    };
                                    d_dp = (d_new - d_old) + lam_pen * (p_new - p_old);
                                    nh_lim = fq_max_win_huff_bits(
                                        vfut,
                                        r0,
                                        rcap,
                                        mean_bits,
                                        cur_V,
                                        d_dp,
                                        cur_bits,
                                        u_bits[gr as usize][ch as usize],
                                        gi.quant.part2_length,
                                    );
                                    if nh_lim < 0 {
                                        gi.quant.l3_enc[st_b as usize..(st_b + n) as usize]
                                            .copy_from_slice(&saved_ix[..n as usize]);
                                        continue;
                                    }
                                }
                                /* Exact count1/rzero fast path: when modifying a band at/beyond bigv with new max <= 1,
                                bigv and all three big-value regions are 100% unchanged; only count1 bits change! */
                                {
                                    let mx_now: i32 = mx;
                                    if st_b >= lo_cur.bigv
                                        && mx_now <= 1
                                        && (lo_cur.bigv == 0
                                            || (gi.quant.l3_enc[(lo_cur.bigv - 2) as usize]
                                                | gi.quant.l3_enc[(lo_cur.bigv - 1) as usize])
                                                as u32
                                                > 1)
                                    {
                                        let mut ii_c: i32 = Min(
                                            SAMPLES_PER_GRANULE as i32,
                                            Max(lo_cur.c1_end, st_b + n),
                                        );
                                        let mut a1_c: i32 = 0;
                                        let mut a2_c: i32 = 0;
                                        let c1_new: i32;
                                        ii_c = ((ii_c + 1) >> 1) << 1;
                                        while ii_c > lo_cur.bigv {
                                            if (gi.quant.l3_enc[(ii_c - 1) as usize]
                                                | gi.quant.l3_enc[(ii_c - 2) as usize])
                                                != 0
                                            {
                                                break;
                                            }
                                            ii_c -= 2;
                                        }
                                        while ii_c - 3 >= lo_cur.bigv {
                                            let p: i32 = ((gi.quant.l3_enc[(ii_c - 4) as usize]
                                                * 2
                                                + gi.quant.l3_enc[(ii_c - 3) as usize])
                                                * 2
                                                + gi.quant.l3_enc[(ii_c - 2) as usize])
                                                * 2
                                                + gi.quant.l3_enc[(ii_c - 1) as usize];
                                            a1_c += t32l[p as usize] as i32;
                                            a2_c += t33l[p as usize] as i32;
                                            ii_c -= 4;
                                        }
                                        if ii_c == lo_cur.bigv {
                                            c1_new = if a1_c > a2_c { a2_c } else { a1_c };
                                            nh = (u_bits[gr as usize][ch as usize]
                                                - gi.quant.part2_length
                                                - lo_cur.c1bits)
                                                + c1_new;
                                            new_ub = nh + gi.quant.part2_length;
                                            new_tot = cur_bits - u_bits[gr as usize][ch as usize]
                                                + new_ub;
                                            new_sh = if mean_bits >= new_tot {
                                                (mean_bits - new_tot) / 8
                                            } else {
                                                -((new_tot - mean_bits + 7) / 8)
                                            };
                                            new_r = r0 + new_sh;
                                            if new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0 {
                                                new_V =
                                                    vfut[(if new_r > rcap { rcap } else { new_r })
                                                        as usize];
                                                delta = d_dp + (new_V - cur_V);
                                                if delta < -1e-6f32 {
                                                    gi.quant.scalefac[b as usize] = sf_new;
                                                    cur_D += d_new - d_old;
                                                    cur_bits = new_tot;
                                                    cur_r = new_r;
                                                    cur_V = new_V;
                                                    u_bits[gr as usize][ch as usize] = new_ub;
                                                    d_old = d_new;
                                                    p_old = p_new;
                                                    if from_tbl != 0 {
                                                        fb_old = fb_new;
                                                    }
                                                    saved_ix[..n as usize].copy_from_slice(
                                                        &gi.quant.l3_enc
                                                            [st_b as usize..(st_b + n) as usize],
                                                    );
                                                    fq_hcache_update_band(
                                                        &mut *hc,
                                                        &gi.quant.l3_enc,
                                                        sfb_l,
                                                        b,
                                                    );
                                                    {
                                                        let nh_ex: i32 = fq_huff_bits_cached(
                                                            gfc,
                                                            gi,
                                                            &mut *hc,
                                                            Some(&mut *lo_cur),
                                                        );
                                                        if nh_ex != nh {
                                                            let ub_ex: i32 =
                                                                nh_ex + gi.quant.part2_length;
                                                            let tot_ex: i32 = cur_bits
                                                                - u_bits[gr as usize][ch as usize]
                                                                + ub_ex;
                                                            let sh_ex: i32 = if mean_bits >= tot_ex
                                                            {
                                                                (mean_bits - tot_ex) / 8
                                                            } else {
                                                                -((tot_ex - mean_bits + 7) / 8)
                                                            };
                                                            cur_bits = tot_ex;
                                                            u_bits[gr as usize][ch as usize] =
                                                                ub_ex;
                                                            cur_r = r0 + sh_ex;
                                                            cur_V = vfut[(if cur_r > rcap {
                                                                rcap
                                                            } else {
                                                                cur_r
                                                            })
                                                                as usize];
                                                        }
                                                    }
                                                    any_imp = 1;
                                                    continue;
                                                }
                                            }
                                            gi.quant.l3_enc[st_b as usize..(st_b + n) as usize]
                                                .copy_from_slice(&saved_ix[..n as usize]);
                                            continue;
                                        }
                                    }
                                    /* Zero-cache-mutation fixed-layout screen for bands inside bigv */
                                    if sfb_l[(b + 1) as usize] < lo_cur.bigv
                                        || (sfb_l[(b + 1) as usize] == lo_cur.bigv && mx_now > 1)
                                    {
                                        let old_bm: i32 = hc.bm[b as usize];
                                        let old_cls: i32 = if old_bm == 0 {
                                            -1
                                        } else if old_bm > 15 {
                                            6
                                        } else {
                                            t.fq_hclass[old_bm as usize] as i32
                                        };
                                        let new_cls: i32 = if mx_now == 0 {
                                            -1
                                        } else if mx_now > 15 {
                                            6
                                        } else {
                                            t.fq_hclass[mx_now as usize] as i32
                                        };
                                        let margin: i32 = if old_cls == new_cls { 1 } else { 4 };
                                        let nh_fix: i32 = fq_huff_fixed_bits_b(
                                            &mut *hc,
                                            &gi.quant.l3_enc,
                                            sfb_l,
                                            lo_cur,
                                            b,
                                            mx_now,
                                            &saved_ix,
                                        );
                                        if nh_fix - margin > nh_lim {
                                            gi.quant.l3_enc[st_b as usize..(st_b + n) as usize]
                                                .copy_from_slice(&saved_ix[..n as usize]);
                                            continue;
                                        }
                                    }
                                }
                                {
                                    saved_bm_b = hc.bm[b as usize];
                                    saved_have = hc.have_cls;
                                    cc = 0;
                                    while cc < 7 {
                                        saved_bacc_b[cc as usize] =
                                            hc.bacc[cc as usize][b as usize];
                                        cc += 1;
                                    }
                                    fq_hcache_update_band(&mut *hc, &gi.quant.l3_enc, sfb_l, b);
                                    nh = fq_huff_bits_cached_lim(
                                        gfc,
                                        gi,
                                        &mut *hc,
                                        None,
                                        nh_lim + 1,
                                    );
                                    if nh <= nh_lim {
                                        new_ub = nh + gi.quant.part2_length;
                                        new_tot =
                                            cur_bits - u_bits[gr as usize][ch as usize] + new_ub;
                                        new_sh = if mean_bits >= new_tot {
                                            (mean_bits - new_tot) / 8
                                        } else {
                                            -((new_tot - mean_bits + 7) / 8)
                                        };
                                        new_r = r0 + new_sh;
                                        if new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0 {
                                            new_V = vfut[(if new_r > rcap { rcap } else { new_r })
                                                as usize];
                                            delta = d_dp + (new_V - cur_V);
                                            if delta < -1e-6f32 {
                                                gi.quant.scalefac[b as usize] = sf_new;
                                                cur_D += d_new - d_old;
                                                cur_bits = new_tot;
                                                cur_r = new_r;
                                                cur_V = new_V;
                                                u_bits[gr as usize][ch as usize] = new_ub;
                                                d_old = d_new;
                                                p_old = p_new;
                                                if from_tbl != 0 {
                                                    fb_old = fb_new;
                                                }
                                                saved_ix[..n as usize].copy_from_slice(
                                                    &gi.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize],
                                                );
                                                fq_huff_bits_cached(
                                                    gfc,
                                                    gi,
                                                    &mut *hc,
                                                    Some(&mut *lo_cur),
                                                );
                                                any_imp = 1;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                gi.quant.l3_enc[st_b as usize..(st_b + n) as usize]
                                    .copy_from_slice(&saved_ix[..n as usize]);
                                hc.bm[b as usize] = saved_bm_b;
                                cc = 0;
                                while cc < 7 {
                                    if ((saved_have >> cc) & 1) != 0 {
                                        hc.bacc[cc as usize][b as usize] =
                                            saved_bacc_b[cc as usize];
                                    } else if ((hc.have_cls >> cc) & 1) != 0 {
                                        hc.bacc[cc as usize][b as usize] =
                                            if cc == 6 || saved_bm_b <= t.fq_hcmax[cc as usize] {
                                                fq_hpairs(
                                                    &gi.quant.l3_enc,
                                                    sfb_l[b as usize],
                                                    sfb_l[(b + 1) as usize],
                                                    cc,
                                                )
                                            } else {
                                                0
                                            };
                                    }
                                    cc += 1;
                                }
                            }
                        }
                    }
                }
                /* Joint gr0/gr1 scalefactor polish on shared scfsi classes omitted:
                fq_frame_eval already jointly optimizes scfsi classes before realize/RDOQ. */
                if false && fp.scfsi_polish != 0 && cfg.mode_gr == 2 {
                    for ch in 0..cfg.channels_out {
                        // Split the two granule rows so gi0/gi1 (and the
                        // hc/lo/bc rows) can be borrowed at once.
                        let (tt_rows0, tt_rows1) = tt.split_at_mut(1);
                        let gi0 = &mut tt_rows0[0][ch as usize];
                        let gi1 = &mut tt_rows1[0][ch as usize];
                        let u0 = &units[ch as usize];
                        let u1 = &units[(2 + ch) as usize];
                        let share_ch: i32 = share[ch as usize];
                        if share_ch == 0
                            || u0.active == 0
                            || u1.active == 0
                            || gi0.granule.block_type != NORM_TYPE
                            || gi1.granule.block_type != NORM_TYPE
                            || have_lo_u[0][ch as usize] == 0
                            || have_lo_u[1][ch as usize] == 0
                        {
                            continue;
                        }
                        {
                            let mult0: i32 = 2 << gi0.quant.scalefac_scale;
                            let mult1: i32 = 2 << gi1.quant.scalefac_scale;
                            let cap1_0: i32 =
                                fq_cap1[fq_slen1[gi0.quant.scalefac_compress as usize] as usize];
                            let cap2_0: i32 =
                                fq_cap2[fq_slen2[gi0.quant.scalefac_compress as usize] as usize];
                            let (hc_rows0, hc_rows1) = hc_u.split_at_mut(1);
                            let hc0 = &mut hc_rows0[0][ch as usize];
                            let hc1 = &mut hc_rows1[0][ch as usize];
                            let (lo_rows0, lo_rows1) = lo_u.split_at_mut(1);
                            let lo0 = &mut lo_rows0[0][ch as usize];
                            let lo1 = &mut lo_rows1[0][ch as usize];
                            let (bc_rows0, bc_rows1) = bc_u.split_at_mut(1);
                            let bc0 = &mut bc_rows0[0][ch as usize];
                            let bc1 = &mut bc_rows1[0][ch as usize];
                            for b in 0..Min(u0.nsf, u1.nsf) {
                                let cl: i32 = if b < 6 {
                                    0
                                } else if b < 11 {
                                    1
                                } else if b < 16 {
                                    2
                                } else {
                                    3
                                };
                                let cap: i32 = if b < 11 { cap1_0 } else { cap2_0 };
                                let sf_old: i32 = gi0.quant.scalefac[b as usize];
                                let n: i32 = gi0.granule.width[b as usize];
                                let st_b: i32 = u0.start[b as usize];
                                let mut ax0 = [0.0f32; SAMPLES_PER_GRANULE];
                                let mut ax1 = [0.0f32; SAMPLES_PER_GRANULE];
                                let mut sv0 = [0i32; SAMPLES_PER_GRANULE];
                                let mut sv1 = [0i32; SAMPLES_PER_GRANULE];
                                let mut s0_o: i32 = gi0.quant.global_gain
                                    - mult0
                                        * (sf_old
                                            + if gi0.quant.preflag != 0 {
                                                pretab[b as usize]
                                            } else {
                                                0
                                            });
                                let mut s1_o: i32 = gi1.quant.global_gain
                                    - mult1
                                        * (sf_old
                                            + if gi1.quant.preflag != 0 {
                                                pretab[b as usize]
                                            } else {
                                                0
                                            });
                                let mut eq0: f32 = 0.0;
                                let mut n0: f32 = 0.0;
                                let mut d0_o: f32 = 0.0f32;
                                let mut p0_o: f32 = 0.0f32;
                                let mut eq1: f32 = 0.0;
                                let mut n1: f32 = 0.0;
                                let mut d1_o: f32 = 0.0f32;
                                let mut p1_o: f32 = 0.0f32;
                                let hp0: i32 = if u0.kappa_u > 0.0f32
                                    && u0.n_eff[b as usize] > 0
                                    && u0.en[b as usize] > u0.xmin[b as usize]
                                {
                                    1
                                } else {
                                    0
                                };
                                let hp1: i32 = if u1.kappa_u > 0.0f32
                                    && u1.n_eff[b as usize] > 0
                                    && u1.en[b as usize] > u1.xmin[b as usize]
                                {
                                    1
                                } else {
                                    0
                                };
                                let k0_o: i32;
                                let k1_o: i32;
                                let mut old_ready: i32 = 0;
                                let mut ax_ready: i32 = 0;
                                let mut sv_ready: i32 = 0;
                                let fb0_o: f32;
                                let fb1_o: f32;
                                if ((share_ch >> cl) & 1) == 0
                                    || cap == 0
                                    || (u0.mxp[b as usize] == 0.0f32
                                        && u1.mxp[b as usize] == 0.0f32)
                                {
                                    continue;
                                }
                                if s0_o < -FQ_SOFF {
                                    s0_o = -FQ_SOFF;
                                }
                                if s0_o >= 300 {
                                    s0_o = 299;
                                }
                                if s1_o < -FQ_SOFF {
                                    s1_o = -FQ_SOFF;
                                }
                                if s1_o >= 300 {
                                    s1_o = 299;
                                }
                                k0_o = u0.szero[b as usize] - s0_o;
                                k1_o = u1.szero[b as usize] - s1_o;
                                fb0_o = if k0_o <= 0 {
                                    0.0f32
                                } else if k0_o < u0.kmax[b as usize] {
                                    u0.fb[0][b as usize][k0_o as usize]
                                } else {
                                    -1.0f32
                                };
                                fb1_o = if k1_o <= 0 {
                                    0.0f32
                                } else if k1_o < u1.kmax[b as usize] {
                                    u1.fb[0][b as usize][k1_o as usize]
                                } else {
                                    -1.0f32
                                };
                                for dsf in [-1i32, 1] {
                                    let sf_new: i32 = sf_old + dsf;
                                    let s0_n: i32;
                                    let s1_n: i32;
                                    let k0_n: i32;
                                    let k1_n: i32;
                                    let mut mx0: i32 = 0;
                                    let mut mx1: i32 = 0;
                                    let mut nh0: i32 = 0;
                                    let mut nh1: i32 = 0;
                                    let ub0: i32;
                                    let ub1: i32;
                                    let new_tot: i32;
                                    let new_sh: i32;
                                    let new_r: i32;
                                    let mut cc: i32;
                                    let mut sbm0: i32 = 0;
                                    let mut shv0: i32 = 0;
                                    let mut sbm1: i32 = 0;
                                    let mut shv1: i32 = 0;
                                    let mut chg0: i32 = 0;
                                    let mut chg1: i32 = 0;
                                    let mut max_sum: i32 = 0;
                                    let mut sba0 = [0u64; 7];
                                    let mut sba1 = [0u64; 7];
                                    let mut eq0_n: f32 = 0.0;
                                    let mut n0_n: f32 = 0.0;
                                    let mut d0_n: f32 = 0.0;
                                    let mut p0_n: f32 = 0.0;
                                    let mut eq1_n: f32 = 0.0;
                                    let mut n1_n: f32 = 0.0;
                                    let mut d1_n: f32 = 0.0;
                                    let mut p1_n: f32 = 0.0;
                                    let mut d_dp: f32;
                                    let new_V: f32;
                                    if sf_new < 0 || sf_new > cap {
                                        continue;
                                    }
                                    s0_n = gi0.quant.global_gain
                                        - mult0
                                            * (sf_new
                                                + if gi0.quant.preflag != 0 {
                                                    pretab[b as usize]
                                                } else {
                                                    0
                                                });
                                    s1_n = gi1.quant.global_gain
                                        - mult1
                                            * (sf_new
                                                + if gi1.quant.preflag != 0 {
                                                    pretab[b as usize]
                                                } else {
                                                    0
                                                });
                                    if s0_n < -FQ_SOFF
                                        || s0_n >= 300
                                        || s1_n < -FQ_SOFF
                                        || s1_n >= 300
                                    {
                                        continue;
                                    }
                                    if u0.mxp[b as usize] * t.fq_istep[(s0_n + FQ_SOFF) as usize]
                                        > 8190.0f32
                                        || u1.mxp[b as usize]
                                            * t.fq_istep[(s1_n + FQ_SOFF) as usize]
                                            > 8190.0f32
                                    {
                                        continue;
                                    }
                                    k0_n = u0.szero[b as usize] - s0_n;
                                    k1_n = u1.szero[b as usize] - s1_n;
                                    if k0_n <= 0
                                        && hc0.bm[b as usize] == 0
                                        && k1_n <= 0
                                        && hc1.bm[b as usize] == 0
                                    {
                                        continue;
                                    }
                                    if old_ready == 0 {
                                        let mut ax0_ok: i32 = 0;
                                        let mut ax1_ok: i32 = 0;
                                        if hc0.bm[b as usize] == 0 {
                                            d0_o = u0.dz[b as usize];
                                            p0_o =
                                                if hp0 != 0 { u0.pz[b as usize] } else { 0.0f32 };
                                        } else if b < SBMAX_l as i32
                                            && ((bc0.valid_mask >> b) & 1u32) != 0
                                        {
                                            d0_o = bc0.dist[b as usize];
                                            p0_o = bc0.pen[b as usize];
                                        } else {
                                            let mut ii_b: i32 = 0;
                                            while ii_b < n {
                                                ax0[ii_b as usize] =
                                                    gi0.granule.xr[(st_b + ii_b) as usize].abs();
                                                ii_b += 1;
                                            }
                                            ax0_ok = 1;
                                            n0 = fq_noise_band_ax_mx(
                                                &ax0,
                                                &gi0.quant.l3_enc[st_b as usize..],
                                                n,
                                                s0_o,
                                                hc0.bm[b as usize],
                                                &mut eq0,
                                            );
                                            d0_o = fq_dist_fast(
                                                u0.p_lo_b[b as usize],
                                                u0.p_hi_b[b as usize],
                                                u0.wxa[b as usize],
                                                fq_eff_noise_m(
                                                    gfc,
                                                    n0,
                                                    eq0,
                                                    u0.en[b as usize],
                                                    u0.sqrt_en[b as usize],
                                                    u0.env_beta[b as usize],
                                                ),
                                                u0.inv_xmin[b as usize],
                                            );
                                            p0_o = if hp0 != 0 {
                                                fq_hole_pen_fast(
                                                    u0.kn[b as usize],
                                                    fp.hole_p,
                                                    u0.hole_scale,
                                                    u0.hole_floor,
                                                    eq0,
                                                    u0.en[b as usize],
                                                    u0.inv_en[b as usize],
                                                )
                                            } else {
                                                0.0f32
                                            };
                                        }
                                        if hc1.bm[b as usize] == 0 {
                                            d1_o = u1.dz[b as usize];
                                            p1_o =
                                                if hp1 != 0 { u1.pz[b as usize] } else { 0.0f32 };
                                        } else if b < SBMAX_l as i32
                                            && ((bc1.valid_mask >> b) & 1u32) != 0
                                        {
                                            d1_o = bc1.dist[b as usize];
                                            p1_o = bc1.pen[b as usize];
                                        } else {
                                            let mut ii_b: i32 = 0;
                                            while ii_b < n {
                                                ax1[ii_b as usize] =
                                                    gi1.granule.xr[(st_b + ii_b) as usize].abs();
                                                ii_b += 1;
                                            }
                                            ax1_ok = 1;
                                            n1 = fq_noise_band_ax_mx(
                                                &ax1,
                                                &gi1.quant.l3_enc[st_b as usize..],
                                                n,
                                                s1_o,
                                                hc1.bm[b as usize],
                                                &mut eq1,
                                            );
                                            d1_o = fq_dist_fast(
                                                u1.p_lo_b[b as usize],
                                                u1.p_hi_b[b as usize],
                                                u1.wxa[b as usize],
                                                fq_eff_noise_m(
                                                    gfc,
                                                    n1,
                                                    eq1,
                                                    u1.en[b as usize],
                                                    u1.sqrt_en[b as usize],
                                                    u1.env_beta[b as usize],
                                                ),
                                                u1.inv_xmin[b as usize],
                                            );
                                            p1_o = if hp1 != 0 {
                                                fq_hole_pen_fast(
                                                    u1.kn[b as usize],
                                                    fp.hole_p,
                                                    u1.hole_scale,
                                                    u1.hole_floor,
                                                    eq1,
                                                    u1.en[b as usize],
                                                    u1.inv_en[b as usize],
                                                )
                                            } else {
                                                0.0f32
                                            };
                                        }
                                        ax_ready = if ax0_ok != 0 && ax1_ok != 0 { 1 } else { 0 };
                                        old_ready = 1;
                                    }
                                    if k0_n < u0.kmax[b as usize] && k1_n < u1.kmax[b as usize] {
                                        /* O(1) exact table lookup + Vfut/fb pre-screen BEFORE quantizing either granule! */
                                        let fb0_n: f32 = if k0_n <= 0 {
                                            0.0f32
                                        } else {
                                            u0.fb[0][b as usize][k0_n as usize]
                                        };
                                        let fb1_n: f32 = if k1_n <= 0 {
                                            0.0f32
                                        } else {
                                            u1.fb[0][b as usize][k1_n as usize]
                                        };
                                        d0_n = if k0_n <= 0 {
                                            u0.dz[b as usize]
                                        } else {
                                            u0.dist[0][b as usize][k0_n as usize]
                                        };
                                        p0_n = if hp0 != 0 {
                                            if k0_n <= 0 {
                                                u0.pz[b as usize]
                                            } else {
                                                u0.fbp[0][b as usize][k0_n as usize] - fb0_n
                                            }
                                        } else {
                                            0.0f32
                                        };
                                        d1_n = if k1_n <= 0 {
                                            u1.dz[b as usize]
                                        } else {
                                            u1.dist[0][b as usize][k1_n as usize]
                                        };
                                        p1_n = if hp1 != 0 {
                                            if k1_n <= 0 {
                                                u1.pz[b as usize]
                                            } else {
                                                u1.fbp[0][b as usize][k1_n as usize] - fb1_n
                                            }
                                        } else {
                                            0.0f32
                                        };
                                        d_dp = (d0_n - d0_o)
                                            + (d1_n - d1_o)
                                            + lam_pen * ((p0_n - p0_o) + (p1_n - p1_o));
                                        {
                                            let v_th: f32 = cur_V - d_dp - 1e-6f32;
                                            if vfut[rcap as usize] >= v_th {
                                                continue;
                                            }
                                            {
                                                let mut lo_r: i32 = 0;
                                                let mut hi_r: i32 = rcap;
                                                while lo_r < hi_r {
                                                    let mid_r: i32 = (lo_r + hi_r) >> 1;
                                                    if vfut[mid_r as usize] < v_th {
                                                        hi_r = mid_r;
                                                    } else {
                                                        lo_r = mid_r + 1;
                                                    }
                                                }
                                                max_sum = (mean_bits - 8 * (lo_r - r0))
                                                    - (cur_bits
                                                        - u_bits[0][ch as usize]
                                                        - u_bits[1][ch as usize])
                                                    - gi0.quant.part2_length
                                                    - gi1.quant.part2_length;
                                            }
                                        }
                                        if max_sum < 0 {
                                            continue;
                                        }
                                        nh0 = u_bits[0][ch as usize] - gi0.quant.part2_length;
                                        nh1 = u_bits[1][ch as usize] - gi1.quant.part2_length;
                                        if fb0_o >= 0.0f32
                                            && fb1_o >= 0.0f32
                                            && ((fb0_n - fb0_o) + (fb1_n - fb1_o)) as i32 - 10
                                                > max_sum - (nh0 + nh1)
                                        {
                                            continue;
                                        }
                                        if sv_ready == 0 {
                                            sv0[..n as usize].copy_from_slice(
                                                &gi0.quant.l3_enc
                                                    [st_b as usize..(st_b + n) as usize],
                                            );
                                            sv1[..n as usize].copy_from_slice(
                                                &gi1.quant.l3_enc
                                                    [st_b as usize..(st_b + n) as usize],
                                            );
                                            sv_ready = 1;
                                        }
                                        mx0 = if k0_n <= 0 {
                                            gi0.quant.l3_enc[st_b as usize..(st_b + n) as usize]
                                                .fill(0);
                                            0
                                        } else {
                                            fq_quant_band_fits(
                                                &xrpow[0][ch as usize][st_b as usize..],
                                                n,
                                                s0_n,
                                                &mut gi0.quant.l3_enc[st_b as usize..],
                                            )
                                        };
                                        mx1 = if k1_n <= 0 {
                                            gi1.quant.l3_enc[st_b as usize..(st_b + n) as usize]
                                                .fill(0);
                                            0
                                        } else {
                                            fq_quant_band_fits(
                                                &xrpow[1][ch as usize][st_b as usize..],
                                                n,
                                                s1_n,
                                                &mut gi1.quant.l3_enc[st_b as usize..],
                                            )
                                        };
                                        chg0 = if gi0.quant.l3_enc
                                            [st_b as usize..(st_b + n) as usize]
                                            != sv0[..n as usize]
                                        {
                                            1
                                        } else {
                                            0
                                        };
                                        chg1 = if gi1.quant.l3_enc
                                            [st_b as usize..(st_b + n) as usize]
                                            != sv1[..n as usize]
                                        {
                                            1
                                        } else {
                                            0
                                        };
                                        if chg0 == 0 && chg1 == 0 {
                                            continue;
                                        }
                                        if chg0 == 0 {
                                            d0_n = d0_o;
                                            p0_n = p0_o;
                                        }
                                        if chg1 == 0 {
                                            d1_n = d1_o;
                                            p1_n = p1_o;
                                        }
                                        if chg0 == 0 || chg1 == 0 {
                                            d_dp = (d0_n - d0_o)
                                                + (d1_n - d1_o)
                                                + lam_pen * ((p0_n - p0_o) + (p1_n - p1_o));
                                            let v_th: f32 = cur_V - d_dp - 1e-6f32;
                                            if vfut[rcap as usize] >= v_th {
                                                if chg0 != 0 {
                                                    gi0.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv0[..n as usize]);
                                                }
                                                if chg1 != 0 {
                                                    gi1.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv1[..n as usize]);
                                                }
                                                continue;
                                            }
                                            {
                                                let mut lo_r: i32 = 0;
                                                let mut hi_r: i32 = rcap;
                                                while lo_r < hi_r {
                                                    let mid_r: i32 = (lo_r + hi_r) >> 1;
                                                    if vfut[mid_r as usize] < v_th {
                                                        hi_r = mid_r;
                                                    } else {
                                                        lo_r = mid_r + 1;
                                                    }
                                                }
                                                max_sum = (mean_bits - 8 * (lo_r - r0))
                                                    - (cur_bits
                                                        - u_bits[0][ch as usize]
                                                        - u_bits[1][ch as usize])
                                                    - gi0.quant.part2_length
                                                    - gi1.quant.part2_length;
                                            }
                                            if max_sum < 0 {
                                                if chg0 != 0 {
                                                    gi0.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv0[..n as usize]);
                                                }
                                                if chg1 != 0 {
                                                    gi1.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv1[..n as usize]);
                                                }
                                                continue;
                                            }
                                        }
                                    } else {
                                        if ax_ready == 0 {
                                            let mut ii_b: i32 = 0;
                                            while ii_b < n {
                                                ax0[ii_b as usize] =
                                                    gi0.granule.xr[(st_b + ii_b) as usize].abs();
                                                ax1[ii_b as usize] =
                                                    gi1.granule.xr[(st_b + ii_b) as usize].abs();
                                                ii_b += 1;
                                            }
                                            ax_ready = 1;
                                        }
                                        if sv_ready == 0 {
                                            sv0[..n as usize].copy_from_slice(
                                                &gi0.quant.l3_enc
                                                    [st_b as usize..(st_b + n) as usize],
                                            );
                                            sv1[..n as usize].copy_from_slice(
                                                &gi1.quant.l3_enc
                                                    [st_b as usize..(st_b + n) as usize],
                                            );
                                            sv_ready = 1;
                                        }
                                        mx0 = fq_quant_noise_fits(
                                            &xrpow[0][ch as usize][st_b as usize..],
                                            &ax0,
                                            n,
                                            s0_n,
                                            u0.mxp[b as usize],
                                            &mut gi0.quant.l3_enc[st_b as usize..],
                                            &mut n0_n,
                                            &mut eq0_n,
                                        );
                                        mx1 = fq_quant_noise_fits(
                                            &xrpow[1][ch as usize][st_b as usize..],
                                            &ax1,
                                            n,
                                            s1_n,
                                            u1.mxp[b as usize],
                                            &mut gi1.quant.l3_enc[st_b as usize..],
                                            &mut n1_n,
                                            &mut eq1_n,
                                        );
                                        chg0 = if gi0.quant.l3_enc
                                            [st_b as usize..(st_b + n) as usize]
                                            != sv0[..n as usize]
                                        {
                                            1
                                        } else {
                                            0
                                        };
                                        chg1 = if gi1.quant.l3_enc
                                            [st_b as usize..(st_b + n) as usize]
                                            != sv1[..n as usize]
                                        {
                                            1
                                        } else {
                                            0
                                        };
                                        if chg0 == 0 && chg1 == 0 {
                                            continue;
                                        }
                                        d0_n = if chg0 != 0 {
                                            fq_dist_fast(
                                                u0.p_lo_b[b as usize],
                                                u0.p_hi_b[b as usize],
                                                u0.wxa[b as usize],
                                                fq_eff_noise_m(
                                                    gfc,
                                                    n0_n,
                                                    eq0_n,
                                                    u0.en[b as usize],
                                                    u0.sqrt_en[b as usize],
                                                    u0.env_beta[b as usize],
                                                ),
                                                u0.inv_xmin[b as usize],
                                            )
                                        } else {
                                            d0_o
                                        };
                                        p0_n = if chg0 != 0 {
                                            if hp0 != 0 {
                                                fq_hole_pen_fast(
                                                    u0.kn[b as usize],
                                                    fp.hole_p,
                                                    u0.hole_scale,
                                                    u0.hole_floor,
                                                    eq0_n,
                                                    u0.en[b as usize],
                                                    u0.inv_en[b as usize],
                                                )
                                            } else {
                                                0.0f32
                                            }
                                        } else {
                                            p0_o
                                        };
                                        d1_n = if chg1 != 0 {
                                            fq_dist_fast(
                                                u1.p_lo_b[b as usize],
                                                u1.p_hi_b[b as usize],
                                                u1.wxa[b as usize],
                                                fq_eff_noise_m(
                                                    gfc,
                                                    n1_n,
                                                    eq1_n,
                                                    u1.en[b as usize],
                                                    u1.sqrt_en[b as usize],
                                                    u1.env_beta[b as usize],
                                                ),
                                                u1.inv_xmin[b as usize],
                                            )
                                        } else {
                                            d1_o
                                        };
                                        p1_n = if chg1 != 0 {
                                            if hp1 != 0 {
                                                fq_hole_pen_fast(
                                                    u1.kn[b as usize],
                                                    fp.hole_p,
                                                    u1.hole_scale,
                                                    u1.hole_floor,
                                                    eq1_n,
                                                    u1.en[b as usize],
                                                    u1.inv_en[b as usize],
                                                )
                                            } else {
                                                0.0f32
                                            }
                                        } else {
                                            p1_o
                                        };
                                        d_dp = (d0_n - d0_o)
                                            + (d1_n - d1_o)
                                            + lam_pen * ((p0_n - p0_o) + (p1_n - p1_o));
                                        {
                                            let v_th: f32 = cur_V - d_dp - 1e-6f32;
                                            if vfut[rcap as usize] >= v_th {
                                                if chg0 != 0 {
                                                    gi0.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv0[..n as usize]);
                                                }
                                                if chg1 != 0 {
                                                    gi1.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv1[..n as usize]);
                                                }
                                                continue;
                                            }
                                            {
                                                let mut lo_r: i32 = 0;
                                                let mut hi_r: i32 = rcap;
                                                while lo_r < hi_r {
                                                    let mid_r: i32 = (lo_r + hi_r) >> 1;
                                                    if vfut[mid_r as usize] < v_th {
                                                        hi_r = mid_r;
                                                    } else {
                                                        lo_r = mid_r + 1;
                                                    }
                                                }
                                                max_sum = (mean_bits - 8 * (lo_r - r0))
                                                    - (cur_bits
                                                        - u_bits[0][ch as usize]
                                                        - u_bits[1][ch as usize])
                                                    - gi0.quant.part2_length
                                                    - gi1.quant.part2_length;
                                            }
                                        }
                                        if max_sum < 0 {
                                            if chg0 != 0 {
                                                gi0.quant.l3_enc
                                                    [st_b as usize..(st_b + n) as usize]
                                                    .copy_from_slice(&sv0[..n as usize]);
                                            }
                                            if chg1 != 0 {
                                                gi1.quant.l3_enc
                                                    [st_b as usize..(st_b + n) as usize]
                                                    .copy_from_slice(&sv1[..n as usize]);
                                            }
                                            continue;
                                        }
                                        nh0 = u_bits[0][ch as usize] - gi0.quant.part2_length;
                                        nh1 = u_bits[1][ch as usize] - gi1.quant.part2_length;
                                    }
                                    {
                                        let mut lim0: i32 = 0;
                                        let mut lim1: i32 = 0;
                                        let mut upd0: i32 = 0;
                                        let mut upd1: i32 = 0;
                                        // The C restore blocks for hc0/hc1 repeat
                                        // verbatim; a macro keeps the expansion
                                        // identical without the repetition.
                                        macro_rules! restore_hc {
                                            ($hc:expr, $gi:expr, $sbm:expr, $shv:expr, $sba:expr) => {{
                                                $hc.bm[b as usize] = $sbm;
                                                cc = 0;
                                                while cc < 7 {
                                                    if (($shv >> cc) & 1) != 0 {
                                                        $hc.bacc[cc as usize][b as usize] =
                                                            $sba[cc as usize];
                                                    } else if (($hc.have_cls >> cc) & 1) != 0 {
                                                        $hc.bacc[cc as usize][b as usize] =
                                                            if $sbm == 0 {
                                                                fq_hpairs_zero(n, cc)
                                                            } else if cc == 6
                                                                || $sbm <= t.fq_hcmax[cc as usize]
                                                            {
                                                                fq_hpairs(
                                                                    &$gi.quant.l3_enc,
                                                                    sfb_l[b as usize],
                                                                    sfb_l[(b + 1) as usize],
                                                                    cc,
                                                                )
                                                            } else {
                                                                0
                                                            };
                                                    }
                                                    cc += 1;
                                                }
                                            }};
                                        }
                                        /* Exact count1/rzero fast path + zero-cache-mutation fixed-layout screen! */
                                        {
                                            let mut est_nh0: i32 = nh0;
                                            let mut est_nh1: i32 = nh1;
                                            let mut m_tot: i32 = 0;
                                            let mut ok_scr: i32 = 1;
                                            let mut ex0: i32 = if chg0 == 0 { 1 } else { 0 };
                                            let mut ex1: i32 = if chg1 == 0 { 1 } else { 0 };
                                            if chg0 != 0 {
                                                if st_b >= lo0.bigv
                                                    && mx0 <= 1
                                                    && (lo0.bigv == 0
                                                        || (gi0.quant.l3_enc
                                                            [(lo0.bigv - 2) as usize]
                                                            | gi0.quant.l3_enc
                                                                [(lo0.bigv - 1) as usize])
                                                            as u32
                                                            > 1)
                                                {
                                                    let mut ii_c: i32 = Min(
                                                        SAMPLES_PER_GRANULE as i32,
                                                        Max(lo0.c1_end, st_b + n),
                                                    );
                                                    let mut a1_c: i32 = 0;
                                                    let mut a2_c: i32 = 0;
                                                    ii_c = ((ii_c + 1) >> 1) << 1;
                                                    while ii_c > lo0.bigv {
                                                        if (gi0.quant.l3_enc[(ii_c - 1) as usize]
                                                            | gi0.quant.l3_enc[(ii_c - 2) as usize])
                                                            != 0
                                                        {
                                                            break;
                                                        }
                                                        ii_c -= 2;
                                                    }
                                                    while ii_c - 3 >= lo0.bigv {
                                                        let p: i32 = ((gi0.quant.l3_enc
                                                            [(ii_c - 4) as usize]
                                                            * 2
                                                            + gi0.quant.l3_enc
                                                                [(ii_c - 3) as usize])
                                                            * 2
                                                            + gi0.quant.l3_enc
                                                                [(ii_c - 2) as usize])
                                                            * 2
                                                            + gi0.quant.l3_enc[(ii_c - 1) as usize];
                                                        a1_c += t32l[p as usize] as i32;
                                                        a2_c += t33l[p as usize] as i32;
                                                        ii_c -= 4;
                                                    }
                                                    if ii_c == lo0.bigv {
                                                        est_nh0 = (nh0 - lo0.c1bits)
                                                            + if a1_c > a2_c { a2_c } else { a1_c };
                                                        nh0 = est_nh0;
                                                        ex0 = 1;
                                                    } else {
                                                        ok_scr = 0;
                                                    }
                                                } else if sfb_l[(b + 1) as usize] < lo0.bigv
                                                    || (sfb_l[(b + 1) as usize] == lo0.bigv
                                                        && mx0 > 1)
                                                {
                                                    let obm: i32 = hc0.bm[b as usize];
                                                    let ocl: i32 = if obm == 0 {
                                                        -1
                                                    } else if obm > 15 {
                                                        6
                                                    } else {
                                                        t.fq_hclass[obm as usize] as i32
                                                    };
                                                    let ncl: i32 = if mx0 == 0 {
                                                        -1
                                                    } else if mx0 > 15 {
                                                        6
                                                    } else {
                                                        t.fq_hclass[mx0 as usize] as i32
                                                    };
                                                    m_tot += if ocl == ncl { 2 } else { 8 };
                                                    est_nh0 = fq_huff_fixed_bits_b(
                                                        &mut *hc0,
                                                        &gi0.quant.l3_enc,
                                                        sfb_l,
                                                        lo0,
                                                        b,
                                                        mx0,
                                                        &sv0,
                                                    );
                                                } else {
                                                    ok_scr = 0;
                                                }
                                            }
                                            if chg1 != 0 {
                                                if st_b >= lo1.bigv
                                                    && mx1 <= 1
                                                    && (lo1.bigv == 0
                                                        || (gi1.quant.l3_enc
                                                            [(lo1.bigv - 2) as usize]
                                                            | gi1.quant.l3_enc
                                                                [(lo1.bigv - 1) as usize])
                                                            as u32
                                                            > 1)
                                                {
                                                    let mut ii_c: i32 = Min(
                                                        SAMPLES_PER_GRANULE as i32,
                                                        Max(lo1.c1_end, st_b + n),
                                                    );
                                                    let mut a1_c: i32 = 0;
                                                    let mut a2_c: i32 = 0;
                                                    ii_c = ((ii_c + 1) >> 1) << 1;
                                                    while ii_c > lo1.bigv {
                                                        if (gi1.quant.l3_enc[(ii_c - 1) as usize]
                                                            | gi1.quant.l3_enc[(ii_c - 2) as usize])
                                                            != 0
                                                        {
                                                            break;
                                                        }
                                                        ii_c -= 2;
                                                    }
                                                    while ii_c - 3 >= lo1.bigv {
                                                        let p: i32 = ((gi1.quant.l3_enc
                                                            [(ii_c - 4) as usize]
                                                            * 2
                                                            + gi1.quant.l3_enc
                                                                [(ii_c - 3) as usize])
                                                            * 2
                                                            + gi1.quant.l3_enc
                                                                [(ii_c - 2) as usize])
                                                            * 2
                                                            + gi1.quant.l3_enc[(ii_c - 1) as usize];
                                                        a1_c += t32l[p as usize] as i32;
                                                        a2_c += t33l[p as usize] as i32;
                                                        ii_c -= 4;
                                                    }
                                                    if ii_c == lo1.bigv {
                                                        est_nh1 = (nh1 - lo1.c1bits)
                                                            + if a1_c > a2_c { a2_c } else { a1_c };
                                                        nh1 = est_nh1;
                                                        ex1 = 1;
                                                    } else {
                                                        ok_scr = 0;
                                                    }
                                                } else if ok_scr != 0
                                                    && (sfb_l[(b + 1) as usize] < lo1.bigv
                                                        || (sfb_l[(b + 1) as usize] == lo1.bigv
                                                            && mx1 > 1))
                                                {
                                                    let obm: i32 = hc1.bm[b as usize];
                                                    let ocl: i32 = if obm == 0 {
                                                        -1
                                                    } else if obm > 15 {
                                                        6
                                                    } else {
                                                        t.fq_hclass[obm as usize] as i32
                                                    };
                                                    let ncl: i32 = if mx1 == 0 {
                                                        -1
                                                    } else if mx1 > 15 {
                                                        6
                                                    } else {
                                                        t.fq_hclass[mx1 as usize] as i32
                                                    };
                                                    m_tot += if ocl == ncl { 2 } else { 8 };
                                                    est_nh1 = fq_huff_fixed_bits_b(
                                                        &mut *hc1,
                                                        &gi1.quant.l3_enc,
                                                        sfb_l,
                                                        lo1,
                                                        b,
                                                        mx1,
                                                        &sv1,
                                                    );
                                                } else {
                                                    ok_scr = 0;
                                                }
                                            }
                                            if ok_scr != 0 && (est_nh0 + est_nh1 - m_tot) > max_sum
                                            {
                                                if chg0 != 0 {
                                                    gi0.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv0[..n as usize]);
                                                }
                                                if chg1 != 0 {
                                                    gi1.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv1[..n as usize]);
                                                }
                                                continue;
                                            }
                                            sbm0 = hc0.bm[b as usize];
                                            shv0 = hc0.have_cls;
                                            sbm1 = hc1.bm[b as usize];
                                            shv1 = hc1.have_cls;
                                            if ex0 == 0 {
                                                let lb_nh1: i32 = if ex1 != 0 {
                                                    nh1
                                                } else if ok_scr != 0 {
                                                    Max(lo1.c1bits, est_nh1 - m_tot)
                                                } else {
                                                    lo1.c1bits
                                                };
                                                lim0 = Min(
                                                    MAX_BITS_PER_CHANNEL - gi0.quant.part2_length,
                                                    max_sum - lb_nh1,
                                                );
                                                if lim0 < 0 {
                                                    gi0.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv0[..n as usize]);
                                                    if chg1 != 0 {
                                                        gi1.quant.l3_enc
                                                            [st_b as usize..(st_b + n) as usize]
                                                            .copy_from_slice(&sv1[..n as usize]);
                                                    }
                                                    continue;
                                                }
                                                cc = 0;
                                                while cc < 7 {
                                                    sba0[cc as usize] =
                                                        hc0.bacc[cc as usize][b as usize];
                                                    cc += 1;
                                                }
                                                fq_hcache_update_band(
                                                    &mut *hc0,
                                                    &gi0.quant.l3_enc,
                                                    sfb_l,
                                                    b,
                                                );
                                                upd0 = 1;
                                                nh0 = fq_huff_bits_cached_lim(
                                                    gfc,
                                                    gi0,
                                                    &mut *hc0,
                                                    None,
                                                    lim0 + 1,
                                                );
                                                if nh0 > lim0 {
                                                    gi0.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv0[..n as usize]);
                                                    if chg1 != 0 {
                                                        gi1.quant.l3_enc
                                                            [st_b as usize..(st_b + n) as usize]
                                                            .copy_from_slice(&sv1[..n as usize]);
                                                    }
                                                    restore_hc!(hc0, gi0, sbm0, shv0, sba0);
                                                    continue;
                                                }
                                            }
                                            if ex1 == 0 {
                                                lim1 = Min(
                                                    MAX_BITS_PER_CHANNEL - gi1.quant.part2_length,
                                                    max_sum - nh0,
                                                );
                                                if lim1 < 0 {
                                                    if chg0 != 0 {
                                                        gi0.quant.l3_enc
                                                            [st_b as usize..(st_b + n) as usize]
                                                            .copy_from_slice(&sv0[..n as usize]);
                                                    }
                                                    gi1.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv1[..n as usize]);
                                                    if upd0 != 0 {
                                                        restore_hc!(hc0, gi0, sbm0, shv0, sba0);
                                                    }
                                                    continue;
                                                }
                                                cc = 0;
                                                while cc < 7 {
                                                    sba1[cc as usize] =
                                                        hc1.bacc[cc as usize][b as usize];
                                                    cc += 1;
                                                }
                                                fq_hcache_update_band(
                                                    &mut *hc1,
                                                    &gi1.quant.l3_enc,
                                                    sfb_l,
                                                    b,
                                                );
                                                upd1 = 1;
                                                nh1 = fq_huff_bits_cached_lim(
                                                    gfc,
                                                    gi1,
                                                    &mut *hc1,
                                                    None,
                                                    lim1 + 1,
                                                );
                                                if nh1 > lim1 {
                                                    if chg0 != 0 {
                                                        gi0.quant.l3_enc
                                                            [st_b as usize..(st_b + n) as usize]
                                                            .copy_from_slice(&sv0[..n as usize]);
                                                    }
                                                    gi1.quant.l3_enc
                                                        [st_b as usize..(st_b + n) as usize]
                                                        .copy_from_slice(&sv1[..n as usize]);
                                                    if upd0 != 0 {
                                                        restore_hc!(hc0, gi0, sbm0, shv0, sba0);
                                                    }
                                                    restore_hc!(hc1, gi1, sbm1, shv1, sba1);
                                                    continue;
                                                }
                                            }
                                            ub0 = nh0 + gi0.quant.part2_length;
                                            ub1 = nh1 + gi1.quant.part2_length;
                                            new_tot = cur_bits
                                                - u_bits[0][ch as usize]
                                                - u_bits[1][ch as usize]
                                                + ub0
                                                + ub1;
                                            new_sh = if mean_bits >= new_tot {
                                                (mean_bits - new_tot) / 8
                                            } else {
                                                -((new_tot - mean_bits + 7) / 8)
                                            };
                                            new_r = r0 + new_sh;
                                            if ub0 <= MAX_BITS_PER_CHANNEL
                                                && ub1 <= MAX_BITS_PER_CHANNEL
                                                && new_r >= 0
                                            {
                                                new_V =
                                                    vfut[(if new_r > rcap { rcap } else { new_r })
                                                        as usize];
                                                if d_dp + (new_V - cur_V) < -1e-6f32 {
                                                    gi0.quant.scalefac[b as usize] = sf_new;
                                                    gi1.quant.scalefac[b as usize] = sf_new;
                                                    cur_D += (d0_n - d0_o) + (d1_n - d1_o);
                                                    cur_bits = new_tot;
                                                    cur_r = new_r;
                                                    cur_V = new_V;
                                                    u_bits[0][ch as usize] = ub0;
                                                    u_bits[1][ch as usize] = ub1;
                                                    d0_o = d0_n;
                                                    p0_o = p0_n;
                                                    d1_o = d1_n;
                                                    p1_o = p1_n;
                                                    if chg0 != 0 {
                                                        sv0[..n as usize].copy_from_slice(
                                                            &gi0.quant.l3_enc[st_b as usize
                                                                ..(st_b + n) as usize],
                                                        );
                                                        if upd0 == 0 {
                                                            fq_hcache_update_band(
                                                                &mut *hc0,
                                                                &gi0.quant.l3_enc,
                                                                sfb_l,
                                                                b,
                                                            );
                                                        }
                                                        {
                                                            let nh0_ex: i32 = fq_huff_bits_cached(
                                                                gfc,
                                                                gi0,
                                                                &mut *hc0,
                                                                Some(&mut *lo0),
                                                            );
                                                            if nh0_ex != nh0 {
                                                                let ub0_ex: i32 =
                                                                    nh0_ex + gi0.quant.part2_length;
                                                                cur_bits +=
                                                                    ub0_ex - u_bits[0][ch as usize];
                                                                u_bits[0][ch as usize] = ub0_ex;
                                                            }
                                                        }
                                                    }
                                                    if chg1 != 0 {
                                                        sv1[..n as usize].copy_from_slice(
                                                            &gi1.quant.l3_enc[st_b as usize
                                                                ..(st_b + n) as usize],
                                                        );
                                                        if upd1 == 0 {
                                                            fq_hcache_update_band(
                                                                &mut *hc1,
                                                                &gi1.quant.l3_enc,
                                                                sfb_l,
                                                                b,
                                                            );
                                                        }
                                                        {
                                                            let nh1_ex: i32 = fq_huff_bits_cached(
                                                                gfc,
                                                                gi1,
                                                                &mut *hc1,
                                                                Some(&mut *lo1),
                                                            );
                                                            if nh1_ex != nh1 {
                                                                let ub1_ex: i32 =
                                                                    nh1_ex + gi1.quant.part2_length;
                                                                cur_bits +=
                                                                    ub1_ex - u_bits[1][ch as usize];
                                                                u_bits[1][ch as usize] = ub1_ex;
                                                            }
                                                        }
                                                    }
                                                    {
                                                        let sh_ex: i32 = if mean_bits >= cur_bits {
                                                            (mean_bits - cur_bits) / 8
                                                        } else {
                                                            -((cur_bits - mean_bits + 7) / 8)
                                                        };
                                                        cur_r = r0 + sh_ex;
                                                        cur_V = vfut[(if cur_r > rcap {
                                                            rcap
                                                        } else {
                                                            cur_r
                                                        })
                                                            as usize];
                                                    }
                                                    any_imp = 1;
                                                    break;
                                                }
                                            }
                                            if chg0 != 0 {
                                                gi0.quant.l3_enc
                                                    [st_b as usize..(st_b + n) as usize]
                                                    .copy_from_slice(&sv0[..n as usize]);
                                            }
                                            if chg1 != 0 {
                                                gi1.quant.l3_enc
                                                    [st_b as usize..(st_b + n) as usize]
                                                    .copy_from_slice(&sv1[..n as usize]);
                                            }
                                            if upd0 != 0 {
                                                restore_hc!(hc0, gi0, sbm0, shv0, sba0);
                                            }
                                            if upd1 != 0 {
                                                restore_hc!(hc1, gi1, sbm1, shv1, sba1);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if any_imp == 0 {
                    break;
                }
                pass_p += 1;
            }
            /* Scalefac_compress (slen1/slen2) drop search: save 5-11 bits/granule by clamping 1-3 outlier scalefactors */
            {
                for ch in 0..cfg.channels_out {
                    for gr in 0..cfg.mode_gr {
                        let ui = (gr * 2 + ch) as usize;
                        let gi = &mut tt[gr as usize][ch as usize];
                        let u = &units[ui];
                        let mult: i32 = 2 << gi.quant.scalefac_scale;
                        let mut comp_cur: i32 = gi.quant.scalefac_compress;
                        let mut n1_u: i32 = 11;
                        let mut n2_u: i32 = 10;
                        if u.active == 0
                            || gi.granule.block_type != NORM_TYPE
                            || gi.granule.max_nonzero_coeff <= 0
                        {
                            continue;
                        }
                        if gr == 1 && share[ch as usize] != 0 {
                            n1_u = (if (share[ch as usize] & 1) != 0 { 0 } else { 6 })
                                + (if (share[ch as usize] & 2) != 0 { 0 } else { 5 });
                            n2_u = (if (share[ch as usize] & 4) != 0 { 0 } else { 5 })
                                + (if (share[ch as usize] & 8) != 0 { 0 } else { 5 });
                        }
                        for grp in 0..2i32 {
                            let b_lo: i32 = if grp == 0 { 0 } else { 11 };
                            let b_hi: i32 = if grp == 0 { Min(11, u.nsf) } else { u.nsf };
                            let sl_cur: i32 = if grp == 0 {
                                fq_slen1[comp_cur as usize]
                            } else {
                                fq_slen2[comp_cur as usize]
                            };
                            let n_u: i32 = if grp == 0 { n1_u } else { n2_u };
                            let sl_try: i32;
                            let cap_try: i32;
                            let mut cnt_over: i32 = 0;
                            let mut over_b = [0i32; 4];
                            let mut new_comp: i32 = -1;
                            let mut new_p2: i32 = 999;
                            let mut other_max: i32 = 0;
                            if sl_cur <= 0 || n_u == 0 {
                                continue;
                            }
                            sl_try = sl_cur - 1;
                            cap_try = if grp == 0 {
                                fq_cap1[sl_try as usize]
                            } else {
                                fq_cap2[sl_try as usize]
                            };
                            for b in 0..u.nsf {
                                let cl: i32 = if b < 6 {
                                    0
                                } else if b < 11 {
                                    1
                                } else if b < 16 {
                                    2
                                } else {
                                    3
                                };
                                if gr == 1 && ((share[ch as usize] >> cl) & 1) != 0 {
                                    continue;
                                }
                                if (b < b_lo || b >= b_hi)
                                    && gi.quant.scalefac[b as usize] > other_max
                                {
                                    other_max = gi.quant.scalefac[b as usize];
                                }
                            }
                            for ii in 0..16i32 {
                                let c1: i32 = fq_cap1[fq_slen1[ii as usize] as usize];
                                let c2: i32 = fq_cap2[fq_slen2[ii as usize] as usize];
                                let ok_g: i32 = if grp == 0 {
                                    if c1 >= cap_try
                                        && fq_slen1[ii as usize] <= sl_try
                                        && c2 >= other_max
                                    {
                                        1
                                    } else {
                                        0
                                    }
                                } else if c2 >= cap_try
                                    && fq_slen2[ii as usize] <= sl_try
                                    && c1 >= other_max
                                {
                                    1
                                } else {
                                    0
                                };
                                let p2: i32 =
                                    fq_slen1[ii as usize] * n1_u + fq_slen2[ii as usize] * n2_u;
                                if ok_g != 0 && p2 < new_p2 {
                                    new_p2 = p2;
                                    new_comp = ii;
                                }
                            }
                            if new_comp < 0 || new_p2 >= gi.quant.part2_length {
                                continue;
                            }
                            for b in b_lo..b_hi {
                                let cl: i32 = if b < 6 {
                                    0
                                } else if b < 11 {
                                    1
                                } else if b < 16 {
                                    2
                                } else {
                                    3
                                };
                                if gi.quant.scalefac[b as usize] > cap_try {
                                    if ((share[ch as usize] >> cl) & 1) != 0 {
                                        cnt_over = 99;
                                        break;
                                    }
                                    if cnt_over < 4 {
                                        over_b[cnt_over as usize] = b;
                                    }
                                    cnt_over += 1;
                                }
                            }
                            if cnt_over == 0 || cnt_over > 3 {
                                continue;
                            }
                            {
                                let mut saved_ix_all = [0i32; SAMPLES_PER_GRANULE];
                                let mut k_o: i32;
                                let saved_hc: FqHcache = hc_u[gr as usize][ch as usize];
                                let mut dD_tot: f32 = 0.0f32;
                                let mut dP_tot: f32 = 0.0f32;
                                let mut ok_q: i32 = 1;
                                saved_ix_all.copy_from_slice(&gi.quant.l3_enc);
                                k_o = 0;
                                while k_o < cnt_over {
                                    let bb: i32 = over_b[k_o as usize];
                                    let n: i32 = gi.granule.width[bb as usize];
                                    let st_b: i32 = u.start[bb as usize];
                                    let mut ax_b = [0.0f32; SAMPLES_PER_GRANULE];
                                    let mut eq_o: f32 = 0.0;
                                    let mut n_o: f32 = 0.0;
                                    let mut eq_n: f32 = 0.0;
                                    let mut n_n: f32 = 0.0;
                                    let d_o: f32;
                                    let d_n: f32;
                                    let p_o: f32;
                                    let p_n: f32;
                                    let mut s_o: i32 = gi.quant.global_gain
                                        - mult
                                            * (gi.quant.scalefac[bb as usize]
                                                + if gi.quant.preflag != 0 {
                                                    pretab[bb as usize]
                                                } else {
                                                    0
                                                });
                                    let s_n: i32 = gi.quant.global_gain
                                        - mult
                                            * (cap_try
                                                + if gi.quant.preflag != 0 {
                                                    pretab[bb as usize]
                                                } else {
                                                    0
                                                });
                                    let hp: i32 = if u.kappa_u > 0.0f32
                                        && u.n_eff[bb as usize] > 0
                                        && u.en[bb as usize] > u.xmin[bb as usize]
                                    {
                                        1
                                    } else {
                                        0
                                    };
                                    let mut ii_b: i32;
                                    if s_o < -FQ_SOFF {
                                        s_o = -FQ_SOFF;
                                    }
                                    if s_o >= 300 {
                                        s_o = 299;
                                    }
                                    if s_n < -FQ_SOFF
                                        || s_n >= 300
                                        || u.mxp[bb as usize] * t.fq_istep[(s_n + FQ_SOFF) as usize]
                                            > 8190.0f32
                                    {
                                        ok_q = 0;
                                        break;
                                    }
                                    ii_b = 0;
                                    while ii_b < n {
                                        ax_b[ii_b as usize] =
                                            gi.granule.xr[(st_b + ii_b) as usize].abs();
                                        ii_b += 1;
                                    }
                                    n_o = fq_noise_band_ax_mx(
                                        &ax_b,
                                        &gi.quant.l3_enc[st_b as usize..],
                                        n,
                                        s_o,
                                        hc_u[gr as usize][ch as usize].bm[bb as usize],
                                        &mut eq_o,
                                    );
                                    d_o = fq_dist_fast(
                                        u.p_lo_b[bb as usize],
                                        u.p_hi_b[bb as usize],
                                        u.wxa[bb as usize],
                                        fq_eff_noise_m(
                                            gfc,
                                            n_o,
                                            eq_o,
                                            u.en[bb as usize],
                                            u.sqrt_en[bb as usize],
                                            u.env_beta[bb as usize],
                                        ),
                                        u.inv_xmin[bb as usize],
                                    );
                                    p_o = if hp != 0 {
                                        fq_hole_pen_fast(
                                            u.kn[bb as usize],
                                            fp.hole_p,
                                            u.hole_scale,
                                            u.hole_floor,
                                            eq_o,
                                            u.en[bb as usize],
                                            u.inv_en[bb as usize],
                                        )
                                    } else {
                                        0.0f32
                                    };
                                    fq_quant_noise_fits(
                                        &xrpow[gr as usize][ch as usize][st_b as usize..],
                                        &ax_b,
                                        n,
                                        s_n,
                                        u.mxp[bb as usize],
                                        &mut gi.quant.l3_enc[st_b as usize..],
                                        &mut n_n,
                                        &mut eq_n,
                                    );
                                    d_n = fq_dist_fast(
                                        u.p_lo_b[bb as usize],
                                        u.p_hi_b[bb as usize],
                                        u.wxa[bb as usize],
                                        fq_eff_noise_m(
                                            gfc,
                                            n_n,
                                            eq_n,
                                            u.en[bb as usize],
                                            u.sqrt_en[bb as usize],
                                            u.env_beta[bb as usize],
                                        ),
                                        u.inv_xmin[bb as usize],
                                    );
                                    p_n = if hp != 0 {
                                        fq_hole_pen_fast(
                                            u.kn[bb as usize],
                                            fp.hole_p,
                                            u.hole_scale,
                                            u.hole_floor,
                                            eq_n,
                                            u.en[bb as usize],
                                            u.inv_en[bb as usize],
                                        )
                                    } else {
                                        0.0f32
                                    };
                                    dD_tot += d_n - d_o;
                                    dP_tot += p_n - p_o;
                                    fq_hcache_update_band(
                                        &mut hc_u[gr as usize][ch as usize],
                                        &gi.quant.l3_enc,
                                        sfb_l,
                                        bb,
                                    );
                                    k_o += 1;
                                }
                                if ok_q != 0 {
                                    let mut lo_try = FqHlayout::default();
                                    let nh: i32 = fq_huff_bits_cached(
                                        gfc,
                                        gi,
                                        &mut hc_u[gr as usize][ch as usize],
                                        Some(&mut lo_try),
                                    );
                                    let new_ub: i32 = nh + new_p2;
                                    let new_tot: i32 =
                                        cur_bits - u_bits[gr as usize][ch as usize] + new_ub;
                                    let new_sh: i32 = if mean_bits >= new_tot {
                                        (mean_bits - new_tot) / 8
                                    } else {
                                        -((new_tot - mean_bits + 7) / 8)
                                    };
                                    let new_r: i32 = r0 + new_sh;
                                    if new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0 {
                                        let new_V: f32 = vfut
                                            [(if new_r > rcap { rcap } else { new_r }) as usize];
                                        if dD_tot + lam_pen * dP_tot + (new_V - cur_V) < -1e-6f32 {
                                            k_o = 0;
                                            while k_o < cnt_over {
                                                gi.quant.scalefac[over_b[k_o as usize] as usize] =
                                                    cap_try;
                                                k_o += 1;
                                            }
                                            gi.quant.scalefac_compress = new_comp;
                                            gi.quant.part2_length = new_p2;
                                            comp_cur = new_comp;
                                            cur_D += dD_tot;
                                            cur_bits = new_tot;
                                            cur_r = new_r;
                                            cur_V = new_V;
                                            u_bits[gr as usize][ch as usize] = new_ub;
                                            lo_u[gr as usize][ch as usize] = lo_try;
                                            continue;
                                        }
                                    }
                                }
                                gi.quant.l3_enc.copy_from_slice(&saved_ix_all);
                                hc_u[gr as usize][ch as usize] = saved_hc;
                            }
                        }
                    }
                }
            }
            /* Post-sf_polish RDOQ omitted: pre-sf_polish RDOQ + sf_polish already converge within noise floor. */
            best_bits = cur_bits;
            best_D = cur_D;
        }
    }
    gr = 0;
    while gr < cfg.mode_gr {
        ch = 0;
        while ch < cfg.channels_out {
            if f.units[(gr * 2 + ch) as usize].active != 0 {
                if have_lo_u[gr as usize][ch as usize] != 0 {
                    let lo = lo_u[gr as usize][ch as usize];
                    let gi = &mut f.tt[gr as usize][ch as usize];
                    gi.huffman.big_values = lo.bigv;
                    gi.huffman.count1 = lo.c1_end;
                    gi.huffman.count1table_select = lo.c1tbl;
                    gi.huffman.count1bits = lo.c1bits;
                    gi.huffman.region0_count = lo.r0c;
                    gi.huffman.region1_count = lo.r1c;
                    gi.huffman.table_select[0] = lo.tbl[0];
                    gi.huffman.table_select[1] = lo.tbl[1];
                    gi.huffman.table_select[2] = lo.tbl[2];
                    gi.huffman.part2_3_length =
                        u_bits[gr as usize][ch as usize] - gi.quant.part2_length;
                } else {
                    fq_huff_final(gfc, &mut f.tt[gr as usize][ch as usize]);
                }
            }
            ch += 1;
        }
        gr += 1;
    }
    *l2_used = best_l2;
    *d_used = best_D;
    Max(best_bits, 0)
}
