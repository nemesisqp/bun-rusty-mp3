//! Port of flame_quant.h:4439-5951: unit construction —
//! `fq_quant_variant`, exact per-band Huffman bit counts
//! (`fq_band_bits_acc`/`fq_band_bits`/`fq_band_bits_rzero`), the
//! fused quantize+noise+bits fast path
//! (`fq_quant_noise_fits_fast`), and `fq_build`, which fills one
//! unit's per-band distortion/bits tables.
//!
//! The NEON/SSE variants (`FQ_NEON`/`FQ_A64` blocks, most of
//! `fq_quant_noise_fits_fast` at 4566-5259 and the 4-wide loop in
//! its escape-table path) are skipped; the scalar C variant is
//! ported, as in a non-NEON C build. Consequences, matching that
//! build: `fq_quant_noise_fits_fast` always reports
//! `dz_done = 0` (the fused rho1 dead-zone result is a NEON-only
//! shortcut; `fq_build` then runs `fq_quant_noise_one` itself),
//! and its other `dz_*` out-parameters are left untouched.
//!
//! Pointer parameters become slices; `n` is kept as in C and the
//! slices must hold at least `n` elements (bands are at most
//! `SAMPLES_PER_GRANULE` lines, as the C stack arrays assume;
//! `fq_band_bits_acc` with `mx == 1` and odd `n` also reads
//! `ix[n]`, exactly as C does). Nullable C pointers become
//! `Option`. C's `goto entries` in `fq_build` becomes the
//! fall-through after the extend/non-extend setup blocks, and
//! C's `ix0` passed as both `ix0_in` and `ix` to
//! `fq_quant_air_c1_fast` becomes a stack snapshot plus the
//! `restore_ix` flag (see the `quant` module docs).

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    // C literals and C clamp/range idioms kept verbatim for
    // traceability (PORTING.md: faithful first).
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::manual_clamp,
    clippy::manual_range_contains,
    clippy::needless_late_init
)]

use super::nn::{fq_high_profile, fq_nn_mus_w};
use super::quant::{
    fq_air_quads_init, fq_band_weight, fq_batch_dist_pen, fq_dist_fast, fq_fast_log2f,
    fq_fast_powf, fq_noise_band, fq_noise_band_ax_mx, fq_preserve_energy, fq_quant_air_c1,
    fq_quant_air_c1_fast, fq_quant_band, fq_quant_band_two, fq_quant_noise_fits,
    fq_quant_noise_one,
};
use super::{
    fq_esc_tables, fq_tables, FqAirQuads, FqGeom, FqUnit, FQ_BIG, FQ_DZMAX, FQ_HMASK,
    FQ_MUS_SIDE_AIR_W, FQ_NONE, FQ_NS, FQ_SOFF, FQ_TAIL,
};
use crate::quantize_pvt::{adj43, pow43};
use crate::tables::{ht, t32l, t33l};
use crate::types::{
    FlameParams, GrInfo, LameInternalFlags, Max, Min, FLOAT, SAMPLES_PER_GRANULE, SHORT_TYPE,
};

/// Port of `fq_quant_variant()` (flame_quant.h:4439-4472):
/// quantize band `b` of unit `u` at step `s` with rounding
/// variant `v` (0 normal, 1 energy-preserving, 2/3 dead zones,
/// with v=3 doubling as count1 HF air coding when `rho2 == 0`);
/// returns the largest value, or -1 on overflow. `xrpow` is the
/// whole granule; the band starts at `u.start[b]`.
pub fn fq_quant_variant(
    fp: &FlameParams,
    u: &FqUnit,
    gi: &GrInfo,
    xrpow: &[FLOAT],
    b: i32,
    s: i32,
    v: i32,
    ix: &mut [i32],
) -> i32 {
    let bu = b as usize;
    let start = u.start[bu] as usize;
    let xp = &xrpow[start..];
    let n = gi.granule.width[bu];
    let mut mx;
    if v == 3
        && fp.rho2 == 0.0f32
        && u.u_air_on != 0
        && ((u.is_short == 0 && b >= 14)
            || (u.is_short != 0
                && fp.short_air > 0.0f32
                && b >= u.nl
                && (u.sfb_smin + (b - u.nl) / 3) >= 9))
        && u.env_beta[bu] > 0.01f32
    {
        let mut ax_tmp = [0.0f32; SAMPLES_PER_GRANULE];
        let xr_b = &gi.granule.xr[start..];
        let qb = if fp.quad_bias > 0.0f32 {
            fp.quad_bias
        } else {
            fq_nn_mus_w[1025]
        };
        let dith = if fp.air_mono > 0.0f32 || fp.short_air > 0.0f32 {
            0.25f32
        } else {
            0.0f32
        };
        let qdyn = if fp.quad_bias > 0.0f32 { 1 } else { 0 };
        for ii in 0..n {
            ax_tmp[ii as usize] = xr_b[ii as usize].abs();
        }
        return fq_quant_air_c1(
            xp,
            &ax_tmp,
            n,
            s,
            u.start[bu],
            u.en[bu],
            u.air_target_u,
            u.air_thr_u,
            qb,
            u.frame_seed_u.wrapping_add((b as u32).wrapping_mul(131)),
            dith,
            qdyn,
            ix,
            None,
            None,
        );
    }
    if v >= 2 {
        return fq_quant_band(xp, n, s, if v == 2 { fp.rho1 } else { fp.rho2 }, ix);
    }
    mx = fq_quant_band(xp, n, s, 1.0f32, ix);
    if v == 1 && mx >= 0 {
        let mut eq = 0.0f32;
        let _ = fq_noise_band(&gi.granule.xr[start..], ix, n, s, &mut eq);
        if fq_preserve_energy(fp, xp, n, s, u.en[bu], eq, ix) > 0 && mx < 1 {
            mx = 1;
        }
    }
    mx
}

/// Port of `fq_band_bits_acc()` (flame_quant.h:4475-4541): bits
/// of a band by itself (cheapest of the suitable Huffman
/// tables), optionally returning the packed table accumulator
/// for O(raised) v1 updates. `gfc` is unused, as in C.
pub fn fq_band_bits_acc(
    gfc: &LameInternalFlags,
    ix: &[i32],
    n: i32,
    mx: i32,
    acc_out: Option<&mut u64>,
) -> i32 {
    let _ = gfc;
    let t = fq_tables();
    if mx == 0 {
        if let Some(acc_out) = acc_out {
            *acc_out = 0;
        }
        return 0;
    }
    if mx == 1 {
        let mut acc0: u64 = 0;
        let mut acc1: u64 = 0;
        let mut i = 0i32;
        while i + 7 < n {
            let iu = i as usize;
            acc0 += t.fq_mx1_pack
                [((ix[iu] << 3) | (ix[iu + 1] << 2) | (ix[iu + 2] << 1) | ix[iu + 3]) as usize];
            acc1 += t.fq_mx1_pack
                [((ix[iu + 4] << 3) | (ix[iu + 5] << 2) | (ix[iu + 6] << 1) | ix[iu + 7]) as usize];
            i += 8;
        }
        let mut acc = acc0 + acc1;
        while i + 3 < n {
            let iu = i as usize;
            acc += t.fq_mx1_pack
                [((ix[iu] << 3) | (ix[iu + 1] << 2) | (ix[iu + 2] << 1) | ix[iu + 3]) as usize];
            i += 4;
        }
        if let Some(acc_out) = acc_out {
            *acc_out = acc;
        }
        let mut b0 = (acc & FQ_HMASK) as i32;
        let mut a1 = ((acc >> 21) & FQ_HMASK) as i32;
        let mut a2 = (acc >> 42) as i32;
        if i < n {
            let iu = i as usize;
            let p = ((ix[iu] * 2 + ix[iu + 1]) * 4) as usize;
            b0 += ht[1].hlen[(ix[iu] * 2 + ix[iu + 1]) as usize] as i32;
            a1 += (t32l[p] as i32 + 1) / 2;
            a2 += (t33l[p] as i32 + 1) / 2;
        }
        if a2 < a1 {
            a1 = a2;
        }
        return if a1 < b0 { a1 } else { b0 };
    }
    if mx > 15 {
        let mut acc: u64 = 0;
        let mut i = 0i32;
        let lin = mx - 15;
        while i < n {
            let iu = i as usize;
            let mut x = ix[iu];
            let mut y = ix[iu + 1];
            let mut ne: u64 = 0;
            if x >= 15 {
                x = 15;
                ne += 1;
            }
            if y >= 15 {
                y = 15;
                ne += 1;
            }
            acc += t.fq_hesc[(x * 16 + y) as usize] + (ne << 42);
            i += 2;
        }
        if let Some(acc_out) = acc_out {
            *acc_out = acc;
        }
        let nesc = (acc >> 42) as i32;
        let (t1, t2) = fq_esc_tables(lin);
        let b1 = (acc & FQ_HMASK) as i32 + nesc * ht[t1 as usize].xlen as i32;
        let b2 = ((acc >> 21) & FQ_HMASK) as i32 + nesc * ht[t2 as usize].xlen as i32;
        return if b1 > b2 { b2 } else { b1 };
    }
    {
        let pack = &t.fq_hpack[t.fq_hclass[mx as usize] as usize];
        let mut acc0: u64 = 0;
        let mut acc1: u64 = 0;
        let mut acc2: u64 = 0;
        let mut acc3: u64 = 0;
        let mut i = 0i32;
        while i + 7 < n {
            let iu = i as usize;
            acc0 += pack[(ix[iu] * 16 + ix[iu + 1]) as usize];
            acc1 += pack[(ix[iu + 2] * 16 + ix[iu + 3]) as usize];
            acc2 += pack[(ix[iu + 4] * 16 + ix[iu + 5]) as usize];
            acc3 += pack[(ix[iu + 6] * 16 + ix[iu + 7]) as usize];
            i += 8;
        }
        acc0 += acc1 + acc2 + acc3;
        while i + 1 < n {
            let iu = i as usize;
            acc0 += pack[(ix[iu] * 16 + ix[iu + 1]) as usize];
            i += 2;
        }
        if let Some(acc_out) = acc_out {
            *acc_out = acc0;
        }
        let mut bits = (acc0 & 0x1fffff) as i32;
        let b1 = ((acc0 >> 21) & 0x1fffff) as i32;
        let b2 = (acc0 >> 42) as i32;
        bits = if b1 < bits { b1 } else { bits };
        bits = if b2 < bits { b2 } else { bits };
        bits
    }
}

/// Port of `fq_band_bits()` (flame_quant.h:4543-4547).
pub fn fq_band_bits(gfc: &LameInternalFlags, ix: &[i32], n: i32, mx: i32) -> i32 {
    fq_band_bits_acc(gfc, ix, n, mx, None)
}

/// Port of `fq_quant_noise_fits_fast()` (flame_quant.h:
/// 4557-5379, scalar path 5260-5379): fused quantize + noise +
/// eq + bit accumulator, bit-exact with `fq_quant_noise_fits` +
/// `fq_band_bits_acc`. The scalar C fuses only the `mx > 15`
/// escape-table case (without writing `ix`); everything else
/// falls back to the two unfused calls. `rho1`/`need_ix0` only
/// feed the skipped NEON path and are unused here, as in a
/// non-NEON C build; `dz_done_out` is set to 0 and the other
/// `dz_*` outs are left untouched. Returns the largest value
/// (`mx_pred` in the fused case, the real max otherwise).
pub fn fq_quant_noise_fits_fast(
    gfc: &LameInternalFlags,
    xp: &[FLOAT],
    ax: &[f32],
    n: i32,
    s: i32,
    mxp: f32,
    rho1: f32,
    need_ix0: i32,
    ix: &mut [i32],
    noise_out: &mut f32,
    eq_out: &mut f32,
    acc_out: &mut u64,
    last_nz_out: &mut i32,
    b0_out: &mut i32,
    dz_done_out: &mut i32,
    dz_mx_out: &mut i32,
    dz_same_out: &mut i32,
    dz_noise_out: &mut f32,
    dz_eq_out: &mut f32,
    dz_b_out: &mut i32,
) -> i32 {
    *dz_done_out = 0;
    let _ = rho1;
    let _ = need_ix0;
    let _ = dz_mx_out;
    let _ = dz_same_out;
    let _ = dz_noise_out;
    let _ = dz_eq_out;
    let _ = dz_b_out;
    let t = fq_tables();
    let adj43_t = &*adj43;
    let pow43_t = &*pow43;
    {
        let istep_f = t.fq_istep[(s + FQ_SOFF) as usize];
        let step_f = t.fq_step[(s + FQ_SOFF) as usize];
        let mx_xf = mxp * istep_f;
        let mx_pred = if (15.0f32..=8190.0f32).contains(&mx_xf) {
            (mx_xf + adj43_t[mx_xf as i32 as usize]) as i32
        } else {
            0
        };
        if mx_pred > 15 && (n & 1) == 0 {
            // Fused mx0 > 15 (escape-table) quantize + noise + eq
            // + fq_hesc bit count (no ix0 stores!)
            let mut acc0: u64 = 0;
            let mut acc1: u64 = 0;
            let mut noise0 = 0.0f32;
            let mut noise1 = 0.0f32;
            let mut eq0 = 0.0f32;
            let mut eq1 = 0.0f32;
            let mut i = 0i32;
            while i + 3 < n {
                let iu = i as usize;
                let x0 = xp[iu] * istep_f;
                let x1 = xp[iu + 1] * istep_f;
                let x2 = xp[iu + 2] * istep_f;
                let x3 = xp[iu + 3] * istep_f;
                let q0 = (x0 + adj43_t[x0 as i32 as usize]) as i32;
                let q1 = (x1 + adj43_t[x1 as i32 as usize]) as i32;
                let q2 = (x2 + adj43_t[x2 as i32 as usize]) as i32;
                let q3 = (x3 + adj43_t[x3 as i32 as usize]) as i32;
                let qv0 = pow43_t[q0 as usize] * step_f;
                let qv1 = pow43_t[q1 as usize] * step_f;
                let qv2 = pow43_t[q2 as usize] * step_f;
                let qv3 = pow43_t[q3 as usize] * step_f;
                let e0 = ax[iu] - qv0;
                let e1 = ax[iu + 1] - qv1;
                let e2 = ax[iu + 2] - qv2;
                let e3 = ax[iu + 3] - qv3;
                let mut c0 = q0;
                let mut c1 = q1;
                let mut c2 = q2;
                let mut c3 = q3;
                let mut ne0: u64 = 0;
                let mut ne1: u64 = 0;
                if c0 >= 15 {
                    c0 = 15;
                    ne0 += 1;
                }
                if c1 >= 15 {
                    c1 = 15;
                    ne0 += 1;
                }
                if c2 >= 15 {
                    c2 = 15;
                    ne1 += 1;
                }
                if c3 >= 15 {
                    c3 = 15;
                    ne1 += 1;
                }
                acc0 += t.fq_hesc[(c0 * 16 + c1) as usize] + (ne0 << 42);
                acc1 += t.fq_hesc[(c2 * 16 + c3) as usize] + (ne1 << 42);
                noise0 += e0 * e0 + e2 * e2;
                noise1 += e1 * e1 + e3 * e3;
                eq0 += qv0 * qv0 + qv2 * qv2;
                eq1 += qv1 * qv1 + qv3 * qv3;
                i += 4;
            }
            while i + 1 < n {
                let iu = i as usize;
                let x0 = xp[iu] * istep_f;
                let x1 = xp[iu + 1] * istep_f;
                let q0 = (x0 + adj43_t[x0 as i32 as usize]) as i32;
                let q1 = (x1 + adj43_t[x1 as i32 as usize]) as i32;
                let qv0 = pow43_t[q0 as usize] * step_f;
                let qv1 = pow43_t[q1 as usize] * step_f;
                let e0 = ax[iu] - qv0;
                let e1 = ax[iu + 1] - qv1;
                let mut c0 = q0;
                let mut c1 = q1;
                let mut ne0: u64 = 0;
                if c0 >= 15 {
                    c0 = 15;
                    ne0 += 1;
                }
                if c1 >= 15 {
                    c1 = 15;
                    ne0 += 1;
                }
                acc0 += t.fq_hesc[(c0 * 16 + c1) as usize] + (ne0 << 42);
                noise0 += e0 * e0;
                noise1 += e1 * e1;
                eq0 += qv0 * qv0;
                eq1 += qv1 * qv1;
                i += 2;
            }
            acc0 += acc1;
            *noise_out = noise0 + noise1;
            *eq_out = eq0 + eq1;
            *acc_out = acc0;
            *last_nz_out = -1;
            let nesc = (acc0 >> 42) as i32;
            let (t1, t2) = fq_esc_tables(mx_pred - 15);
            let b1 = (acc0 & FQ_HMASK) as i32 + nesc * ht[t1 as usize].xlen as i32;
            let b2 = ((acc0 >> 21) & FQ_HMASK) as i32 + nesc * ht[t2 as usize].xlen as i32;
            *b0_out = if b1 > b2 { b2 } else { b1 };
            return mx_pred;
        }
        {
            let mx0 = fq_quant_noise_fits(xp, ax, n, s, mxp, ix, noise_out, eq_out);
            *b0_out = fq_band_bits_acc(gfc, ix, n, mx0, Some(acc_out));
            *last_nz_out = -1;
            mx0
        }
    }
}

/// Port of `fq_band_bits_rzero()` (flame_quant.h:5382-5396):
/// exact count1 bit count for the highest band, where trailing
/// zero quads are rzero (0 bits) when `trim_rzero` is set.
pub fn fq_band_bits_rzero(
    gfc: &LameInternalFlags,
    ix: &[i32],
    n: i32,
    mx: i32,
    trim_rzero: i32,
) -> i32 {
    if trim_rzero == 0 || mx != 1 {
        return fq_band_bits(gfc, ix, n, mx);
    }
    let mut n_eff = n;
    while n_eff >= 4
        && (ix[(n_eff - 1) as usize]
            | ix[(n_eff - 2) as usize]
            | ix[(n_eff - 3) as usize]
            | ix[(n_eff - 4) as usize])
            == 0
    {
        n_eff -= 4;
    }
    if n_eff <= 0 {
        return 0;
    }
    fq_band_bits(gfc, ix, n_eff, 1)
}

/// Port of `fq_build()` (flame_quant.h:5398-5951): fill unit
/// `u` for granule `gi` — per-band weights, masking thresholds,
/// energies, and the distortion/bits tables per rounding
/// variant and quantizer step, stopping where finer steps cost
/// less than `dstop` distortion. With `extend` set, only bands
/// previously truncated are deepened (their tables continue
/// from the old `kmax`). `gm` is the C nullable geometry;
/// `l3_xmin`/`xrpow` are the granule's thresholds and
/// `|xr|^(3/4)`.
pub fn fq_build(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    gm: Option<&FqGeom>,
    gi: &GrInfo,
    l3_xmin: &[FLOAT],
    xrpow: &[FLOAT],
    u: &mut FqUnit,
    dstop: f32,
    extend: i32,
    is_side: i32,
    stereo_t_env: f32,
) {
    let cfg = &gfc.cfg;
    let t = fq_tables();
    let adj43_t = &*adj43;
    let mut ix = [0i32; SAMPLES_PER_GRANULE];
    let hz_l = cfg.samplerate_out as f32 / 1152.0f32;
    let hz_s = cfg.samplerate_out as f32 / 384.0f32;
    let lp_hz = if cfg.lowpass2 > 0.0f32 {
        0.5f32 * cfg.lowpass2 * cfg.samplerate_out as f32
    } else {
        0.0f32
    };
    let dzmax = FQ_DZMAX as i32;
    let use_gm = match gm {
        Some(gm) => gm.ready != 0 && gm.nb == gi.granule.psymax && gm.nsf == gi.granule.sfbmax,
        None => false,
    };

    if extend == 0 {
        u.nb = gi.granule.psymax;
        u.nsf = gi.granule.sfbmax;
        u.is_short = (gi.granule.block_type == SHORT_TYPE) as i32;
        u.is_mixed = if u.is_short != 0 && gi.granule.mixed_block_flag != 0 {
            1
        } else {
            0
        };
        u.nl = if u.is_mixed != 0 {
            gi.granule.psy_lmax
        } else {
            0
        };
        u.sfb_smin = if u.is_mixed != 0 {
            gi.granule.sfb_smin
        } else {
            0
        };
        u.sfbdivide = if u.is_short != 0 {
            gi.granule.sfbdivide
        } else {
            11
        };
        u.kappa_u = if is_side != 0 && fp.side_kappa >= 0.0f32 {
            fp.side_kappa
        } else {
            fp.kappa
        };
        u.hcap_u = fp.hole_lam_cap
            * (if use_gm
                && gm.is_some_and(|gm| gm.mus_active != 0 || gm.u_active != 0)
                && gm.is_some_and(|gm| gm.mus_hcap_mul > 0.0f32)
            {
                gm.map_or(1.0f32, |gm| gm.mus_hcap_mul)
            } else {
                1.0f32
            });
        u.stereo_t_u = stereo_t_env;
        u.is_side_u = is_side;
        u.u_air_on = if fp.mus_nn_scale > 0.0f32
            || fp.air_mono > 0.0f32
            || fp.short_air > 0.0f32
            || (use_gm && gm.is_some_and(|gm| gm.u_active != 0))
        {
            1
        } else {
            0
        };
        u.air_target_u = if fp.air_target > 0.0f32 {
            fp.air_target
        } else if use_gm && gm.is_some_and(|gm| gm.air_target_g > 0.0f32) {
            gm.map_or(0.0f32, |gm| gm.air_target_g)
        } else {
            fq_nn_mus_w[1021]
        };
        u.air_thr_u = if use_gm && gm.is_some_and(|gm| gm.air_thr_g > 0.0f32) {
            gm.map_or(0.0f32, |gm| gm.air_thr_g)
        } else {
            fq_nn_mus_w[1022]
        };
        u.last_active_b = u.nb - 1;
        if use_gm && gm.is_some_and(|gm| gm.u_active != 0) && u.is_short == 0 {
            let mut lab = u.nb - 1;
            for bb in 0..u.nb {
                let bbu = bb as usize;
                let st_ = gfc.scalefac_band.l[bbu];
                let en_ = gfc.scalefac_band.l[bbu + 1];
                let mut m2 = 0.0f32;
                u.zb_u[bbu] = gm.map_or(0.0f32, |gm| gm.zb[bbu]);
                for ii in st_..en_ {
                    let v = gi.granule.xr[ii as usize].abs();
                    if v > m2 {
                        m2 = v;
                    }
                }
                if m2 > 1e-12f32 {
                    lab = bb;
                }
            }
            u.last_active_b = lab;
        }
        u.p_lo_u = fp.p;
        u.p_hi_u = if fp.p_hi > 0.0f32 {
            fp.p_hi
        } else if fp.stereo_p_hi > 0.0f32 {
            fp.p + stereo_t_env * (fp.stereo_p_hi - fp.p)
        } else {
            0.0f32
        };
        if gm.is_some() && is_side == 0 && u.is_short == 0 && fp.nn_scale > 0.0f32 {
            if let Some(gm) = gm {
                if gm.dp_lo != 0.0f32 {
                    u.p_lo_u = Min(Max(u.p_lo_u + gm.dp_lo, 0.72f32), 1.35f32);
                }
                if u.p_hi_u > 0.0f32 && gm.dp_hi != 0.0f32 {
                    u.p_hi_u = Min(Max(u.p_hi_u + gm.dp_hi, 1.00f32), 1.65f32);
                }
            }
        }
        u.hole_scale = 3.0102999566f32 / fp.hole_db;
        u.hole_floor = 10.0f32.powf(-0.1f32 * fp.hole_db);
        let mut j = 0i32;
        for b in 0..u.nb {
            u.start[b as usize] = j;
            j += gi.granule.width[b as usize];
        }
        u.start[u.nb as usize] = j;
    }

    // Optional decoupled inter-frame vs intra-frame alpha
    // reference scale
    let mut xmin_ref_pow = 1.0f32;
    if extend == 0 && fp.alpha_band >= 0.0f32 && fp.alpha != fp.alpha_band {
        let mut sw = 0.0f64;
        let mut sl = 0.0f64;
        for b in 0..u.nb {
            let bu = b as usize;
            let wb = if use_gm {
                gm.map_or(1.0f32, |gm| gm.wz[bu])
            } else {
                1.0f32
            };
            if l3_xmin[bu] > 1e-20f32 && wb > 0.0f32 {
                sw += wb as f64;
                sl += wb as f64 * (l3_xmin[bu] as f64).ln();
            }
        }
        if sw > 0.0f64 {
            xmin_ref_pow = ((fp.alpha - fp.alpha_band) as f64 * (sl / sw)).exp() as f32;
        }
    }

    let high_prof = fq_high_profile(gfc);
    // Band scratch, reused across bands (C stack arrays are
    // uninitialized; every read is within the band width and
    // preceded by a write this band, so reuse is exact and avoids
    // re-zeroing 3 x 576 elements per band).
    let mut ax = [0.0f32; SAMPLES_PER_GRANULE];
    let mut ix0 = [0i32; SAMPLES_PER_GRANULE];
    let mut ix2 = [0i32; SAMPLES_PER_GRANULE];
    for b in 0..u.nb {
        let bu = b as usize;
        let start = u.start[bu] as usize;
        let xr = &gi.granule.xr[start..];
        let xp = &xrpow[start..];
        let n = gi.granule.width[bu];
        let mut n_eff: i32;
        let mut en = 0.0f32;
        let mut mxp = 0.0f32;
        let xmin = if extend != 0 { u.xmin[bu] } else { l3_xmin[bu] };
        let xa = if extend != 0 {
            u.xa[bu]
        } else if fp.alpha_band >= 0.0f32 {
            xmin_ref_pow
                * (if fp.alpha_band != 0.0f32 {
                    fq_fast_powf(xmin, fp.alpha_band)
                } else {
                    1.0f32
                })
        } else if fp.alpha != 0.0f32 {
            fq_fast_powf(xmin, fp.alpha)
        } else {
            1.0f32
        };
        let inv_xmin: f32;
        let inv_en: f32;
        let wxa: f32;
        let mut kn_b: f32;
        let p_base = if extend != 0 {
            u.p_lo_b[bu]
        } else if use_gm
            && gm.is_some_and(|gm| gm.mus_active != 0 || gm.u_active != 0)
            && u.is_short == 0
            && is_side == 0
        {
            Min(
                Max(u.p_lo_u + gm.map_or(0.0f32, |gm| gm.mus_dplo[bu]), 0.65f32),
                1.90f32,
            )
        } else {
            u.p_lo_u
        };
        let p_hi_u = if extend != 0 {
            u.p_hi_b[bu]
        } else if use_gm
            && gm.is_some_and(|gm| gm.mus_active != 0 || gm.u_active != 0)
            && u.is_short == 0
            && u.p_hi_u > 0.0f32
        {
            Min(
                Max(
                    u.p_hi_u
                        + if is_side != 0 {
                            gm.map_or(0.0f32, |gm| gm.mus_dsphi[bu])
                        } else {
                            gm.map_or(0.0f32, |gm| gm.mus_dphi[bu])
                        },
                    0.95f32,
                ),
                2.35f32,
            )
        } else {
            u.p_hi_u
        };
        let hole_p = fp.hole_p;
        let mut env_beta_b = 0.0f32;
        let sqrt_en_b: f32;
        let h_scale = u.hole_scale;
        let h_floor = u.hole_floor;
        let mut extra = 0i32;
        let has_pen_b: bool;
        let mut s0: i32;

        if extend != 0 {
            if u.trunc[bu] == 0 {
                continue;
            }
            en = u.en[bu];
            mxp = u.mxp[bu];
            s0 = u.szero[bu];
            n_eff = u.n_eff[bu];
            let _ = n_eff; // C local, unread on the extend path
            inv_xmin = u.inv_xmin[bu];
            inv_en = u.inv_en[bu];
            wxa = u.wxa[bu];
            kn_b = u.kn[bu];
            u.trunc[bu] = 0;
            env_beta_b = u.env_beta[bu];
            sqrt_en_b = u.sqrt_en[bu];
            has_pen_b = kn_b > 0.0f32 && en > xmin;
            if !has_pen_b && u.kmax[bu] == 1 && u.dz[bu] < dstop {
                u.trunc[bu] = 1;
                continue;
            }
            if u.kmax[bu] == 1 && u.szero[bu] == 0 && mxp >= 1e-12f32 {
                s0 =
                    (210.0f64 + (16.0f64 / 3.0f64) * (mxp as f64 / 0.5946f64).log2()).ceil() as i32;
                if s0 > 298 {
                    s0 = 298;
                }
                if s0 < -FQ_SOFF + 1 {
                    s0 = -FQ_SOFF + 1;
                }
                while s0 > -FQ_SOFF + 1 && mxp * t.fq_istep[(s0 - 1 + FQ_SOFF) as usize] < 0.5945f32
                {
                    s0 -= 1;
                }
                while s0 < 298 && mxp * t.fq_istep[(s0 + FQ_SOFF) as usize] >= 0.5945f32 {
                    s0 += 1;
                }
                u.szero[bu] = s0;
            }
            for i in 0..n {
                ax[i as usize] = xr[i as usize].abs();
            }
            // goto entries
        } else {
            if use_gm {
                u.w[bu] = gm.map_or(0.0f32, |gm| gm.w_band[bu]);
                if u.is_short == 0 && b == 21 && fp.sfb21_w > 0.0f32 {
                    u.w[bu] *= fp.sfb21_w;
                }
                n_eff = gm.map_or(0, |gm| gm.n_eff[bu]);
                u.n_eff[bu] = n_eff;
            } else {
                // weight: the width of the band in Bark, and a
                // third of it for each window of a short block
                let lo;
                let hi_orig;
                let b_is_short = if u.is_short != 0 && b >= u.nl { 1 } else { 0 };
                if b_is_short != 0 {
                    let sfb = u.sfb_smin + (b - u.nl) / 3;
                    lo = gfc.scalefac_band.s[sfb as usize] as f32 * hz_s;
                    hi_orig = gfc.scalefac_band.s[(sfb + 1) as usize] as f32 * hz_s;
                } else {
                    lo = u.start[bu] as f32 * hz_l;
                    hi_orig = (u.start[bu] + n) as f32 * hz_l;
                }
                let hi = if lp_hz > 0.0f32 && hi_orig > lp_hz {
                    Max(lo, lp_hz)
                } else {
                    hi_orig
                };
                u.w[bu] = fq_band_weight(fp, lo, hi, b_is_short);
                let _fc = 0.5f32 * (lo + hi);
                if lp_hz > 0.0f32 && hi_orig > lp_hz {
                    if hi <= lo {
                        n_eff = 0;
                    } else {
                        n_eff = Max(1, (n as f32 * (hi - lo) / (hi_orig - lo) + 0.5f32) as i32);
                    }
                } else {
                    n_eff = n;
                }
                if b >= u.nsf {
                    n_eff = 0;
                }
                u.n_eff[bu] = n_eff;
                if u.is_short == 0 && b == 21 && fp.sfb21_w > 0.0f32 {
                    u.w[bu] *= fp.sfb21_w;
                }
            }

            {
                let mut mx_ax = 0.0f32;
                for i in 0..n {
                    let iu = i as usize;
                    let axi = xr[iu].abs();
                    ax[iu] = axi;
                    en += axi * axi;
                    if axi > mx_ax {
                        mx_ax = axi;
                    }
                    if xp[iu] > mxp {
                        mxp = xp[iu];
                    }
                }
                sqrt_en_b = if en > 0.0f32 { en.sqrt() } else { 0.0f32 };
                if use_gm
                    && gm.is_some_and(|gm| gm.mus_active != 0 || gm.u_active != 0)
                    && u.is_short == 0
                    && en > 0.0f32
                {
                    if is_side == 0 && b >= 14 {
                        env_beta_b = gm.map_or(0.0f32, |gm| gm.mus_env[bu]);
                    } else if is_side != 0 && gm.is_some_and(|gm| gm.mus_active != 0) && b >= 16 {
                        env_beta_b =
                            Min(FQ_MUS_SIDE_AIR_W * stereo_t_env * fp.mus_nn_scale, 0.75f32);
                    }
                }
                if (is_side == 0 || fp.stereo_air != 0) && en > 0.0f32 {
                    let first_air_band = if fp.stereo_air != 0 { 14 } else { 17 };
                    if fp.air_mono > 0.0f32 && u.is_short == 0 && b >= first_air_band {
                        let pk_a = mx_ax * mx_ax;
                        let mut ton_a = 0.0f32;
                        let ramp_a = Min(
                            1.0f32,
                            (b - first_air_band + 1) as f32
                                * (if fp.stereo_air != 0 { 0.25f32 } else { 0.5f32 }),
                        );
                        if n >= 4 {
                            let rn = 0.58f32 + 0.69314718f32 * fq_fast_log2f(n as f32);
                            let rt = Max(0.7f32 * n as f32, rn * 1.3f32);
                            ton_a = Min(
                                Max(
                                    fq_fast_log2f(pk_a * n as f32 / (en * rn))
                                        / fq_fast_log2f(rt / rn),
                                    0.0f32,
                                ),
                                1.0f32,
                            );
                        }
                        let eb_m = fp.air_mono * ramp_a * (1.0f32 - ton_a);
                        if eb_m > env_beta_b {
                            env_beta_b = eb_m;
                        }
                    } else if fp.short_air > 0.0f32
                        && u.is_short != 0
                        && b >= u.nl
                        && (u.sfb_smin + (b - u.nl) / 3) >= 9
                    {
                        let pk_a = mx_ax * mx_ax;
                        let mut ton_a = 0.0f32;
                        if n >= 4 {
                            let rn = 0.58f32 + 0.69314718f32 * fq_fast_log2f(n as f32);
                            let rt = Max(0.7f32 * n as f32, rn * 1.3f32);
                            ton_a = Min(
                                Max(
                                    fq_fast_log2f(pk_a * n as f32 / (en * rn))
                                        / fq_fast_log2f(rt / rn),
                                    0.0f32,
                                ),
                                1.0f32,
                            );
                        }
                        let eb_s = fp.short_air * (1.0f32 - ton_a);
                        if eb_s > env_beta_b {
                            env_beta_b = eb_s;
                        }
                    }
                }
                if fp.mid_env > 0.0f32 && u.is_short == 0 && en > 0.0f32 && b >= 5 && b <= 16 {
                    let mut eb_mid = fp.mid_env;
                    if fp.mid_env_mode != 0 && n >= 4 {
                        let pk_m = mx_ax * mx_ax;
                        let rn = 0.58f32 + 0.69314718f32 * fq_fast_log2f(n as f32);
                        let rt = Max(0.7f32 * n as f32, rn * 1.3f32);
                        let ton_m = Min(
                            Max(
                                fq_fast_log2f(pk_m * n as f32 / (en * rn)) / fq_fast_log2f(rt / rn),
                                0.0f32,
                            ),
                            1.0f32,
                        );
                        eb_mid = if fp.mid_env_mode == 1 {
                            fp.mid_env * (1.0f32 - 0.5f32 * ton_m)
                        } else {
                            fp.mid_env * ton_m
                        };
                    }
                    if eb_mid > env_beta_b {
                        env_beta_b = eb_mid;
                    }
                }
            }
            if fq_high_profile(gfc) != 0 && en > 1e-20f32 && n >= 4 {
                // Use all lines to estimate occupancy. A single
                // peak over a diffuse background should not turn
                // off envelope coding.
                let mut mass = 0.0f32;
                let short_band = u.is_short != 0 && b >= u.nl;
                for i in 0..n {
                    mass += ax[i as usize];
                }
                let density = Min(
                    1.0f32,
                    Max(0.0f32, (mass * mass / (n as f32 * en) - 0.18f32) * 2.2f32),
                );
                let start_hz = if short_band {
                    gfc.scalefac_band.s[(u.sfb_smin + (b - u.nl) / 3) as usize] as f32 * hz_s
                } else {
                    u.start[bu] as f32 * hz_l
                };
                let center_hz =
                    start_hz + 0.5f32 * n as f32 * (if short_band { hz_s } else { hz_l });
                let blend = (0.2f32 + (if is_side != 0 { 0.60f32 } else { 0.54f32 }) * density)
                    * Min(1.0f32, center_hz / 5000.0f32);
                // Keep fine structure in the presence range.
                let presence = Min(1.0f32, Max(0.0f32, (center_hz - 1200.0f32) / 2500.0f32))
                    * Min(1.0f32, Max(0.0f32, (8500.0f32 - center_hz) / 2700.0f32));
                env_beta_b = Max(env_beta_b, blend) * (1.0f32 - 0.35f32 * presence);
                u.w[bu] *= 1.0f32 + 0.38f32 * presence;
                // Favor the last octave gradually, especially the
                // side component. Keep the presence-band
                // objective for voice and harmonics.
                if center_hz > 12000.0f32 {
                    let edge = Min(1.0f32, (center_hz - 12000.0f32) / 3000.0f32);
                    env_beta_b = Max(env_beta_b, 0.65f32);
                    u.w[bu] *= 1.0f32 + edge * (if is_side != 0 { 1.25f32 } else { 1.0f32 });
                }
                u.w[bu] *= (if is_side != 0 { 1.10f32 } else { 1.0f32 })
                    * (1.0f32
                        + 0.16f32 * Min(1.0f32, Max(0.0f32, (center_hz - 6500.0f32) / 5000.0f32)));
            }
            u.env_beta[bu] = env_beta_b;
            u.sqrt_en[bu] = sqrt_en_b;
            u.p_lo_b[bu] = p_base;
            u.p_hi_b[bu] = p_hi_u;
            inv_xmin = 1.0f32 / xmin;
            inv_en = if en > 0.0f32 { 1.0f32 / en } else { 0.0f32 };
            wxa = u.w[bu] * xa;
            kn_b = u.kappa_u
                * n_eff as f32
                * (if use_gm {
                    gm.map_or(1.0f32, |gm| gm.kap_mul[bu])
                } else {
                    1.0f32
                });
            if is_side != 0
                && u.is_short == 0
                && fp.side_kappa_mid > 0.0f32
                && b >= 4
                && b <= 14
                && stereo_t_env > 0.25f32
            {
                kn_b += fp.side_kappa_mid * n_eff as f32;
            }
            has_pen_b = kn_b > 0.0f32 && en > xmin;
            u.xmin[bu] = xmin;
            u.xa[bu] = xa;
            u.en[bu] = en;
            u.inv_xmin[bu] = inv_xmin;
            u.inv_en[bu] = inv_en;
            u.wxa[bu] = wxa;
            u.kn[bu] = kn_b;
            u.dz[bu] = fq_dist_fast(p_base, p_hi_u, wxa, en, inv_xmin);
            u.pz[bu] = if has_pen_b { kn_b } else { 0.0f32 };
            u.kmax[bu] = 1;
            u.szero[bu] = 0;
            u.trunc[bu] = 0;
            u.has_v[bu] = 0;
            u.vk_lo[1][bu] = FQ_NS as u8;
            u.vk_hi[1][bu] = 0;
            u.vk_lo[2][bu] = FQ_NS as u8;
            u.vk_hi[2][bu] = 0;
            u.vk_lo[3][bu] = FQ_NS as u8;
            u.vk_hi[3][bu] = 0;
            u.mxp[bu] = mxp;
            if mxp < 1e-12f32 {
                continue;
            }
            // Exact lossless skip: if zeroing a penalty-free band
            // already costs < 1 bit at l2_floor, no nonzero step
            // can win unless fq_extend() later deepens the floor.
            if !has_pen_b && u.dz[bu] < dstop {
                u.trunc[bu] = 1;
                continue;
            }
            s0 = (210.0f64 + (16.0f64 / 3.0f64) * (mxp as f64 / 0.5946f64).log2()).ceil() as i32;
            if s0 > 298 {
                s0 = 298;
            }
            if s0 < -FQ_SOFF + 1 {
                s0 = -FQ_SOFF + 1;
            }
            while s0 > -FQ_SOFF + 1 && mxp * t.fq_istep[(s0 - 1 + FQ_SOFF) as usize] < 0.5945f32 {
                s0 -= 1;
            }
            while s0 < 298 && mxp * t.fq_istep[(s0 + FQ_SOFF) as usize] >= 0.5945f32 {
                s0 += 1;
            }
            u.szero[bu] = s0;
        }

        // entries:
        {
            let k_start = if extend != 0 { u.kmax[bu] } else { 1 };
            let old_hv = if extend != 0 { u.has_v[bu] } else { 0 };
            let noise_stop;
            let mut n0_buf = [0.0f32; FQ_NS + 4];
            let mut eq0_buf = [0.0f32; FQ_NS + 4];
            let mut fb0_buf = [0.0f32; FQ_NS + 4];
            let mut v_n = [[0.0f32; FQ_NS + 4]; 3];
            let mut v_eq = [[0.0f32; FQ_NS + 4]; 3];
            let mut v_fb = [[0.0f32; FQ_NS + 4]; 3];
            let mut d_tmp = [0.0f32; FQ_NS + 4];
            let mut p_tmp = [0.0f32; FQ_NS + 4];
            let mut v_idx = [[0i32; FQ_NS]; 3];
            let mut v_cnt = [0i32; 3];
            let mut cnt0 = 0i32;

            let air_elig = u.u_air_on != 0
                && fp.rho2 == 0.0f32
                && ((u.is_short == 0 && b >= 14)
                    || (u.is_short != 0
                        && fp.short_air > 0.0f32
                        && b >= u.nl
                        && (u.sfb_smin + (b - u.nl) / 3) >= 9))
                && env_beta_b > 0.01f32;
            let air_qb = if fp.quad_bias > 0.0f32 {
                fp.quad_bias
            } else {
                fq_nn_mus_w[1025]
            };
            let air_dith_amt = if fp.air_mono > 0.0f32 || fp.short_air > 0.0f32 {
                0.25f32
            } else {
                0.0f32
            };
            let air_qdyn = if fp.quad_bias > 0.0f32 { 1 } else { 0 };
            let air_seed = u.frame_seed_u.wrapping_add((b as u32).wrapping_mul(131));
            let mut air_aq_buf = FqAirQuads::default();
            let mut air_prepped = 0i32;
            if dstop <= 0.0f32 {
                noise_stop = -1.0f32;
            } else if wxa <= 0.0f32 {
                noise_stop = FQ_BIG;
            } else {
                let r_stop = dstop / wxa;
                let pe_stop = if p_hi_u > 0.0f32 && r_stop > 1.0f32 {
                    p_hi_u
                } else {
                    p_base
                };
                noise_stop = xmin
                    * (if pe_stop == 1.0f32 {
                        r_stop
                    } else {
                        fq_fast_powf(r_stop, 1.0f32 / pe_stop)
                    });
            }
            let k_loop_start = k_start;
            for k in k_loop_start..FQ_NS as i32 {
                let s = s0 - k;
                let mut mxv = [0i32; 2];
                let mut same = [0i32; 3];
                let mut b0 = 0i32;
                let mut noise0 = 0.0f32;
                let mut eq0 = 0.0f32;
                let mut acc0: u64 = 0;
                if s < -FQ_SOFF {
                    break;
                }
                if mxp * t.fq_istep[(s + FQ_SOFF) as usize] > 8190.0f32 {
                    break;
                }
                let mut last_nz_q = -1i32;
                let mut dz_done = 0i32;
                let mut dz_mx = 0i32;
                let mut dz_same = 1i32;
                let mut dz_b = 0i32;
                let mut dz_noise = 0.0f32;
                let mut dz_eq = 0.0f32;
                let need_ix0_b =
                    if air_elig || fp.rho2 > 0.0f32 || (b >= u.last_active_b && u.is_short == 0) {
                        1
                    } else {
                        0
                    };
                let mx0 = fq_quant_noise_fits_fast(
                    gfc,
                    xp,
                    &ax,
                    n,
                    s,
                    mxp,
                    if fp.rho2 == 0.0f32 { fp.rho1 } else { 0.0f32 },
                    need_ix0_b,
                    &mut ix0,
                    &mut noise0,
                    &mut eq0,
                    &mut acc0,
                    &mut last_nz_q,
                    &mut b0,
                    &mut dz_done,
                    &mut dz_mx,
                    &mut dz_same,
                    &mut dz_noise,
                    &mut dz_eq,
                    &mut dz_b,
                );
                // the zeros at the end of the last band are past
                // the end of the count1 region
                if b >= u.last_active_b && u.is_short == 0 && mx0 == 1 {
                    let mut n_eff = if last_nz_q >= 0 { last_nz_q } else { n };
                    if last_nz_q < 0 {
                        while n_eff >= 4
                            && (ix0[(n_eff - 1) as usize]
                                | ix0[(n_eff - 2) as usize]
                                | ix0[(n_eff - 3) as usize]
                                | ix0[(n_eff - 4) as usize])
                                == 0
                        {
                            n_eff -= 4;
                        }
                    }
                    last_nz_q = n_eff; // for the air variant below, which trims from here too
                    if n_eff <= 0 {
                        b0 = 0;
                    } else if n_eff < n && (n & 3) == 0 {
                        let acc_t = acc0 - (((n - n_eff) >> 2) as u64) * t.fq_mx1_pack[0];
                        let t_b0 = (acc_t & FQ_HMASK) as i32;
                        let t_a1 = ((acc_t >> 21) & FQ_HMASK) as i32;
                        let t_a2 = (acc_t >> 42) as i32;
                        let t_mn = if t_a2 < t_a1 { t_a2 } else { t_a1 };
                        b0 = if t_b0 < t_mn { t_b0 } else { t_mn };
                    } else if n_eff < n {
                        b0 = fq_band_bits(gfc, &ix0, n_eff, 1);
                    }
                }
                if b0 >= FQ_NONE {
                    break;
                }
                n0_buf[cnt0 as usize] = noise0;
                eq0_buf[cnt0 as usize] = eq0;
                fb0_buf[cnt0 as usize] = b0 as f32;
                cnt0 += 1;
                // Legacy v=1 energy-preserving rounding omitted:
                // superseded by quad-aware count1 air_c1 (v=3).
                // wider dead zones provide better rate-distortion
                // candidates for small-amplitude bands
                if mx0 <= dzmax && (fp.rho1 > 0.0f32 || fp.rho2 > 0.0f32) {
                    if fp.rho2 > 0.0f32 {
                        let mut v2_ok = 0i32;
                        // C passes ix0/ix2/ix as ix0/ixa/ixb and
                        // &mxv[0]/&mxv[1]/same as the outs.
                        let (mxv0, mxv1) = {
                            let mut m0 = 0i32;
                            let mut m1 = 0i32;
                            fq_quant_band_two(
                                xp, n, s, mxp, fp.rho1, fp.rho2, &ix0, &mut ix2, &mut ix, &mut m0,
                                &mut m1, &mut same,
                            );
                            (m0, m1)
                        };
                        mxv[0] = mxv0;
                        mxv[1] = mxv1;
                        if fp.rho1 > 0.0f32 && mxv[0] > 0 && same[0] == 0 {
                            let mut ea = 0.0f32;
                            let na = fq_noise_band_ax_mx(&ax, &ix2, n, s, mxv[0], &mut ea);
                            let vc = v_cnt[1];
                            v_cnt[1] += 1;
                            v_idx[1][vc as usize] = k;
                            v_n[1][vc as usize] = na;
                            v_eq[1][vc as usize] = ea;
                            v_fb[1][vc as usize] = fq_band_bits(gfc, &ix2, n, mxv[0]) as f32;
                            v2_ok = 1;
                        }
                        if mxv[1] > 0 && same[1] == 0 && !(v2_ok != 0 && same[2] != 0) {
                            let mut eb_v = 0.0f32;
                            let nb_v = fq_noise_band_ax_mx(&ax, &ix, n, s, mxv[1], &mut eb_v);
                            let vc = v_cnt[2];
                            v_cnt[2] += 1;
                            v_idx[2][vc as usize] = k;
                            v_n[2][vc as usize] = nb_v;
                            v_eq[2][vc as usize] = eb_v;
                            v_fb[2][vc as usize] = fq_band_bits(gfc, &ix, n, mxv[1]) as f32;
                        }
                    } else if dz_done != 0 {
                        if dz_mx > 0 && dz_same == 0 {
                            let vc = v_cnt[1];
                            v_cnt[1] += 1;
                            v_idx[1][vc as usize] = k;
                            v_n[1][vc as usize] = dz_noise;
                            v_eq[1][vc as usize] = dz_eq;
                            v_fb[1][vc as usize] = dz_b as f32;
                        }
                    } else if mxp * t.fq_istep[(s + FQ_SOFF) as usize]
                        >= 1.0f32 - fp.rho1 * adj43_t[0]
                    {
                        let mut na = 0.0f32;
                        let mut ea = 0.0f32;
                        let b_dz = fq_quant_noise_one(
                            xp,
                            &ax,
                            n,
                            s,
                            mxp,
                            fp.rho1,
                            &ix0,
                            &mut ix2,
                            &mut mxv[0],
                            &mut same[0],
                            &mut na,
                            &mut ea,
                        );
                        if mxv[0] > 0 && same[0] == 0 {
                            let vc = v_cnt[1];
                            v_cnt[1] += 1;
                            v_idx[1][vc as usize] = k;
                            v_n[1][vc as usize] = na;
                            v_eq[1][vc as usize] = ea;
                            v_fb[1][vc as usize] = (if b_dz >= 0 {
                                b_dz
                            } else {
                                fq_band_bits(gfc, &ix2, n, mxv[0])
                            }) as f32;
                        }
                    }
                }
                if air_elig && mx0 <= 1 && eq0 < en * 0.90f32 {
                    let step_s = t.fq_step[(s + FQ_SOFF) as usize];
                    let step2_s = step_s * step_s;
                    let skip_air = mx0 == 1
                        && (u.is_short == 0 || b < u.last_active_b)
                        && (u.air_target_u * en - eq0) < 0.49f32 * step2_s;
                    if !skip_air && mxp >= u.air_thr_u * t.fq_step34[(s + FQ_SOFF) as usize] {
                        let mut na_c1 = 0.0f32;
                        let mut ea_c1 = 0.0f32;
                        let mut b_c1 = -1i32;
                        let trim_rz = if b >= u.last_active_b { 1 } else { 0 };
                        if air_prepped == 0 {
                            let min_xp_cut = (u.air_thr_u / t.fq_qthr[1]) * mxp * 0.999f32;
                            fq_air_quads_init(
                                &mut air_aq_buf,
                                xp,
                                n,
                                u.start[bu],
                                air_seed,
                                air_dith_amt,
                                min_xp_cut,
                            );
                            air_prepped = 1;
                        }
                        // C passes ix0 as both ix0_in and ix;
                        // snapshot + restore_ix (module docs).
                        let mut ix0_in = [0i32; SAMPLES_PER_GRANULE];
                        ix0_in[..n as usize].copy_from_slice(&ix0[..n as usize]);
                        let mx_c1 = fq_quant_air_c1_fast(
                            xp,
                            &ax,
                            Some(&ix0_in),
                            mx0,
                            noise0,
                            eq0,
                            Some(&air_aq_buf),
                            None,
                            None,
                            n,
                            s,
                            u.start[bu],
                            en,
                            u.air_target_u,
                            u.air_thr_u,
                            air_qb,
                            air_seed,
                            air_dith_amt,
                            air_qdyn,
                            &mut ix0,
                            Some(&mut na_c1),
                            Some(&mut ea_c1),
                            acc0,
                            last_nz_q,
                            trim_rz,
                            Some(&mut b_c1),
                            true,
                        );
                        if mx_c1 == 1 {
                            let vc = v_cnt[2];
                            v_cnt[2] += 1;
                            v_idx[2][vc as usize] = k;
                            v_n[2][vc as usize] = na_c1;
                            v_eq[2][vc as usize] = ea_c1;
                            v_fb[2][vc as usize] = (if b_c1 >= 0 {
                                b_c1
                            } else {
                                fq_band_bits_rzero(gfc, &ix0, n, 1, trim_rz)
                            }) as f32;
                        }
                    }
                }
                u.kmax[bu] = k + 1;
                if noise0 < xmin * fp.fine {
                    break;
                }
                if noise0 < noise_stop {
                    extra += 1;
                    if extra > FQ_TAIL as i32 {
                        u.trunc[bu] = 1;
                        break;
                    }
                }
            }
            let k_end = u.kmax[bu];
            // Batch 4-wide NEON eff_noise + dist + hole_pen for v=0
            if cnt0 > 0 {
                let pad0 = (cnt0 + 3) & !3;
                for j in cnt0..pad0 {
                    n0_buf[j as usize] = 0.0f32;
                    eq0_buf[j as usize] = en;
                }
                fq_batch_dist_pen(
                    cnt0,
                    &n0_buf,
                    &eq0_buf,
                    p_base,
                    p_hi_u,
                    wxa,
                    inv_xmin,
                    has_pen_b as i32,
                    kn_b,
                    hole_p,
                    h_scale,
                    h_floor,
                    en,
                    inv_en,
                    high_prof,
                    sqrt_en_b,
                    env_beta_b,
                    &mut d_tmp,
                    &mut p_tmp,
                );
                if has_pen_b {
                    for j in 0..cnt0 {
                        let ju = j as usize;
                        let kk = (k_start + j) as usize;
                        u.dist[0][bu][kk] = d_tmp[ju];
                        u.fb[0][bu][kk] = fb0_buf[ju];
                        u.fbp[0][bu][kk] = fb0_buf[ju] + p_tmp[ju];
                    }
                } else {
                    for j in 0..cnt0 {
                        let ju = j as usize;
                        let kk = (k_start + j) as usize;
                        u.dist[0][bu][kk] = d_tmp[ju];
                        u.fb[0][bu][kk] = fb0_buf[ju];
                    }
                }
            }
            // Deferred fill + batched NEON eff_noise + dist/pen
            // for populated extra variants only
            for vi in 0..3usize {
                let v = vi + 1;
                let vc = v_cnt[vi];
                let had = (old_hv >> v) & 1;
                if vc == 0 && had == 0 {
                    continue;
                }
                let fill_lo = if extend != 0 && had == 0 { 1 } else { k_start };
                {
                    if has_pen_b {
                        for j in fill_lo..k_end {
                            u.dist[v][bu][j as usize] = FQ_BIG;
                            u.fb[v][bu][j as usize] = 0.0f32;
                            u.fbp[v][bu][j as usize] = 0.0f32;
                        }
                    } else {
                        for j in fill_lo..k_end {
                            u.dist[v][bu][j as usize] = FQ_BIG;
                            u.fb[v][bu][j as usize] = 0.0f32;
                        }
                    }
                    if vc > 0 {
                        let padv = (vc + 3) & !3;
                        let v_env_beta = if vi == 2 && fp.rho2 > 0.0f32 {
                            0.0f32
                        } else {
                            env_beta_b
                        };
                        for j in vc..padv {
                            v_n[vi][j as usize] = 0.0f32;
                            v_eq[vi][j as usize] = en;
                        }
                        fq_batch_dist_pen(
                            vc,
                            &v_n[vi],
                            &v_eq[vi],
                            p_base,
                            p_hi_u,
                            wxa,
                            inv_xmin,
                            has_pen_b as i32,
                            kn_b,
                            hole_p,
                            h_scale,
                            h_floor,
                            en,
                            inv_en,
                            high_prof,
                            sqrt_en_b,
                            v_env_beta,
                            &mut d_tmp,
                            &mut p_tmp,
                        );
                        if has_pen_b {
                            for j in 0..vc {
                                let kk = v_idx[vi][j as usize] as usize;
                                u.dist[v][bu][kk] = d_tmp[j as usize];
                                u.fb[v][bu][kk] = v_fb[vi][j as usize];
                                u.fbp[v][bu][kk] = v_fb[vi][j as usize] + p_tmp[j as usize];
                            }
                        } else {
                            for j in 0..vc {
                                let kk = v_idx[vi][j as usize] as usize;
                                u.dist[v][bu][kk] = d_tmp[j as usize];
                                u.fb[v][bu][kk] = v_fb[vi][j as usize];
                            }
                        }
                        u.has_v[bu] |= (1 << v) as u8;
                        if v_idx[vi][0] < u.vk_lo[v][bu] as i32 {
                            u.vk_lo[v][bu] = v_idx[vi][0] as u8;
                        }
                        if v_idx[vi][(vc - 1) as usize] + 1 > u.vk_hi[v][bu] as i32 {
                            u.vk_hi[v][bu] = (v_idx[vi][(vc - 1) as usize] + 1) as u8;
                        }
                    }
                }
            }
            if u.has_v[bu] == 0 && k_end > k_start {
                u.var[bu][k_start as usize..k_end as usize].fill(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gfc() -> LameInternalFlags {
        LameInternalFlags::default()
    }

    #[test]
    fn band_bits_zero_and_count1() {
        let gfc = gfc();
        let zeros = [0i32; 16];
        let mut acc = 99u64;
        assert_eq!(fq_band_bits_acc(&gfc, &zeros, 16, 0, Some(&mut acc)), 0);
        assert_eq!(acc, 0);
        // One nonzero quad among zeros: cheapest count1 coding of
        // a single 1 in 16 lines.
        let mut ix = [0i32; 17];
        ix[0] = 1;
        let bits = fq_band_bits(&gfc, &ix, 16, 1);
        assert!(bits > 0 && bits < 16, "bits={bits}");
        // rzero trim drops trailing zero quads entirely.
        assert_eq!(
            fq_band_bits_rzero(&gfc, &ix, 16, 1, 1),
            fq_band_bits(&gfc, &ix, 4, 1)
        );
        assert_eq!(fq_band_bits_rzero(&gfc, &zeros, 16, 1, 1), 0);
        assert_eq!(fq_band_bits_rzero(&gfc, &ix, 16, 1, 0), bits);
    }

    #[test]
    fn band_bits_classes_agree_with_accumulator() {
        let gfc = gfc();
        // Deterministic pseudo-random band, values 0..=20.
        let mut ix = [0i32; 64];
        let mut st = 0x1234_5678u32;
        for v in ix.iter_mut() {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((st >> 24) % 21) as i32;
        }
        for mx in [2, 3, 5, 7, 15, 16, 20] {
            let capped: Vec<i32> = ix.iter().map(|&x| Min(x, mx)).collect();
            let mut acc = 0u64;
            let with_acc = fq_band_bits_acc(&gfc, &capped, 64, mx, Some(&mut acc));
            assert_eq!(with_acc, fq_band_bits(&gfc, &capped, 64, mx));
            assert!(with_acc > 0);
        }
    }

    #[test]
    fn quant_noise_fits_fast_escape_path_matches_unfused() {
        let gfc = gfc();
        // Band whose max quantizes well past 15 at step 210.
        let n = 32i32;
        let mut xp = [0.0f32; 32];
        let mut ax = [0.0f32; 32];
        for i in 0..32usize {
            ax[i] = 40.0 + (i as f32) * 3.0;
            xp[i] = ax[i].powf(0.75);
        }
        let mxp = xp.iter().copied().fold(0.0f32, f32::max);
        let s = 210;
        let mut ix = [7i32; 32];
        let (mut noise, mut eq, mut acc, mut last_nz, mut b0) = (0.0, 0.0, 0u64, 0, 0);
        let (mut dz_done, mut dz_mx, mut dz_same, mut dz_b) = (9, 9, 9, 9);
        let (mut dz_noise, mut dz_eq) = (9.0f32, 9.0f32);
        let mx = fq_quant_noise_fits_fast(
            &gfc,
            &xp,
            &ax,
            n,
            s,
            mxp,
            0.5,
            1,
            &mut ix,
            &mut noise,
            &mut eq,
            &mut acc,
            &mut last_nz,
            &mut b0,
            &mut dz_done,
            &mut dz_mx,
            &mut dz_same,
            &mut dz_noise,
            &mut dz_eq,
            &mut dz_b,
        );
        assert!(mx > 15, "mx={mx}");
        assert_eq!(dz_done, 0);
        assert_eq!(last_nz, -1);
        // Fused path does not write ix.
        assert!(ix.iter().all(|&v| v == 7));
        // Unfused reference: same noise/eq/bits.
        let mut ix2 = [0i32; 32];
        let (mut noise2, mut eq2) = (0.0f32, 0.0f32);
        let mx2 = fq_quant_noise_fits(&xp, &ax, n, s, mxp, &mut ix2, &mut noise2, &mut eq2);
        assert_eq!(mx, mx2);
        assert_eq!(noise, noise2);
        assert_eq!(eq, eq2);
        let mut acc2 = 0u64;
        assert_eq!(b0, fq_band_bits_acc(&gfc, &ix2, n, mx2, Some(&mut acc2)));
        assert_eq!(acc, acc2);
    }

    #[test]
    fn quant_noise_fits_fast_small_max_falls_back() {
        let gfc = gfc();
        let xp = [0.5f32, 1.0, 0.25, 2.0, 0.0, 0.75, 1.5, 0.1];
        let ax: Vec<f32> = xp.iter().map(|x| x.powf(4.0 / 3.0)).collect();
        let mxp = 2.0f32;
        let mut ix = [0i32; 8];
        let (mut noise, mut eq, mut acc, mut last_nz, mut b0) = (0.0, 0.0, 0u64, 0, 0);
        let (mut dz_done, mut dz_mx, mut dz_same, mut dz_b) = (9, 9, 9, 9);
        let (mut dz_noise, mut dz_eq) = (9.0f32, 9.0f32);
        let mx = fq_quant_noise_fits_fast(
            &gfc,
            &xp,
            &ax,
            8,
            210,
            mxp,
            0.5,
            0,
            &mut ix,
            &mut noise,
            &mut eq,
            &mut acc,
            &mut last_nz,
            &mut b0,
            &mut dz_done,
            &mut dz_mx,
            &mut dz_same,
            &mut dz_noise,
            &mut dz_eq,
            &mut dz_b,
        );
        assert!(mx <= 15);
        assert_eq!(b0, fq_band_bits(&gfc, &ix, 8, mx));
        assert_eq!(dz_done, 0);
    }
}
