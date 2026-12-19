//! Port of flame_quant.h:2350-4438: fast math, band distortion /
//! hole penalty, band quantization + noise, energy-preserving
//! rounding, and count1 HF air coding.
//!
//! The NEON/SSE variants (`FQ_NEON`/`FQ_A64` blocks, including the
//! 4-wide `fq_fast_log2f_v4`/`fq_fast_exp2f_v4` and the NEON
//! `fq_batch_dist_pen`) are skipped; the scalar C variant of every
//! function is ported, so accumulation order is the scalar order
//! (e.g. `fq_quant_noise_one` always returns -1, where the NEON
//! path could return a bit count; callers then compute bits
//! themselves, as in a non-NEON C build).
//!
//! Pointer parameters become slices; `n` is kept as in C and the
//! slices must hold at least `n` elements (bands are at most
//! `SAMPLES_PER_GRANULE` lines, as the C stack arrays assume).
//! Nullable C pointers become `Option`. Two C pointer-identity
//! tests cannot be expressed with slices and become explicit:
//! `fq_quant_air_c1_fast` takes a `restore_ix` flag for C's
//! `ix == ix0_in`, and `fq_preserve_energy` (C: `ix0 == ix_out`)
//! snapshots `ix` on the stack before calling the fast path.

// excessive_precision: float literals keep the C digits verbatim.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::excessive_precision
)]

use super::{fq_tables, FqAirQuads, FQ_HMASK, FQ_SOFF};
use crate::quantize_pvt::{adj43, pow43};
use crate::tables::{ht, t32l, t33l};
use crate::types::{FlameParams, Max, Min, FLOAT, SAMPLES_PER_GRANULE};

/// Port of `fq_fast_log2f()` (flame_quant.h:2350-2368).
#[inline]
pub fn fq_fast_log2f(x: f32) -> f32 {
    let u = x.to_bits();
    let u2 = u.wrapping_add(0x004a_fb0d);
    let e = (u2 >> 23) as i32 - 127;
    let m_bits = (u2 & 0x007f_ffff).wrapping_add(0x3f35_04f3);
    let m = f32::from_bits(m_bits);
    let f = m - 1.0f32;
    let f2 = f * f;
    // Degree-6 minimax polynomial for log2(1+f)/f on
    // [sqrt(0.5)-1, sqrt(2)-1], max err 3.8e-6
    let p0 = 1.44270180f32 + f * -0.72120847f32;
    let p1 = 0.47979388f32 + f * -0.36641326f32;
    let p2 = 0.31840712f32 + f * -0.20685812f32;
    e as f32 + f * (p0 + f2 * (p1 + f2 * p2))
}

/// Port of `fq_fast_exp2f()` (flame_quant.h:2370-2387).
#[inline]
pub fn fq_fast_exp2f(x: f32) -> f32 {
    if x < -126.0f32 {
        return 0.0f32;
    }
    let xc = if x > 127.0f32 { 127.0f32 } else { x };
    let xi = (xc + 126.0f32) as i32 - 126;
    let f = xc - xi as f32;
    let f2 = f * f;
    // Degree-4 Chebyshev minimax for 2^f on [0, 1], max rel err 3.5e-6
    let p = (1.00000349f32 + f * 0.69297292f32)
        + f2 * ((0.24160436f32 + f * 0.05174500f32) + f2 * 0.01367031f32);
    let scale_bits = ((xi + 127) as u32) << 23;
    let scale = f32::from_bits(scale_bits);
    p * scale
}

/// Port of `fq_fast_powf()` (flame_quant.h:2389-2395).
#[inline]
pub fn fq_fast_powf(x: f32, p: f32) -> f32 {
    if x <= 0.0f32 {
        return 0.0f32;
    }
    fq_fast_exp2f(p * fq_fast_log2f(x))
}

/// Port of `fq_dist_fast()` (flame_quant.h:2397-2407):
/// division-free band distortion `wxa * (noise * inv_xmin) ^ pe`.
#[inline]
pub fn fq_dist_fast(p: f32, p_hi: f32, wxa: f32, noise: f32, inv_xmin: f32) -> f32 {
    if noise <= 0.0f32 {
        return 0.0f32;
    }
    let x = noise * inv_xmin;
    let pe = if p_hi > 0.0f32 && x > 1.0f32 { p_hi } else { p };
    wxa * if pe == 1.0f32 { x } else { fq_fast_powf(x, pe) }
}

/// Port of `fq_hole_pen_fast()` (flame_quant.h:2409-2432):
/// division-free hole penalty with exact saturation early-out
/// (`eq <= en * hole_floor` -> `kn`).
#[inline]
pub fn fq_hole_pen_fast(
    kn: f32,
    hole_p: f32,
    hole_scale: f32,
    hole_floor: f32,
    eq: f32,
    en: f32,
    inv_en: f32,
) -> f32 {
    if eq >= en {
        return 0.0f32;
    }
    if eq <= en * hole_floor {
        return kn;
    }
    let mut v = -hole_scale * fq_fast_log2f(eq * inv_en);
    if v >= 1.0f32 {
        return kn;
    }
    if v <= 0.0f32 {
        return 0.0f32;
    }
    if hole_p != 1.0f32 {
        if hole_p == 1.5f32 {
            v = v * v.sqrt();
        } else if hole_p == 2.0f32 {
            v = v * v;
        } else {
            v = fq_fast_powf(v, hole_p);
        }
    }
    kn * v
}

/// Port of the scalar `fq_batch_dist_pen()` (flame_quant.h:
/// 2598-2620; the NEON variant at 2468-2596 is skipped): batch
/// distortion + hole penalty for `cnt` contiguous entries.
pub fn fq_batch_dist_pen(
    cnt: i32,
    n_in: &[f32],
    eq_in: &[f32],
    p_base: f32,
    p_hi_u: f32,
    wxa: f32,
    inv_xmin: f32,
    has_pen: i32,
    kn_b: f32,
    hole_p: f32,
    h_scale: f32,
    h_floor: f32,
    en: f32,
    inv_en: f32,
    high_prof: i32,
    sqrt_en: f32,
    env_beta: f32,
    d_out: &mut [f32],
    p_out: &mut [f32],
) {
    // Runtime SIMD dispatch (see simd_tier): the per-entry
    // distortion/penalty polynomials auto-vectorize; each entry's
    // arithmetic is unchanged, so output bytes are identical.
    #[cfg(target_arch = "x86_64")]
    match super::simd_tier() {
        // SAFETY: tier checked the required features.
        2 => unsafe {
            return fq_batch_dist_pen_avx512(
                cnt, n_in, eq_in, p_base, p_hi_u, wxa, inv_xmin, has_pen, kn_b, hole_p, h_scale,
                h_floor, en, inv_en, high_prof, sqrt_en, env_beta, d_out, p_out,
            );
        },
        1 => unsafe {
            return fq_batch_dist_pen_avx2(
                cnt, n_in, eq_in, p_base, p_hi_u, wxa, inv_xmin, has_pen, kn_b, hole_p, h_scale,
                h_floor, en, inv_en, high_prof, sqrt_en, env_beta, d_out, p_out,
            );
        },
        _ => {}
    }
    fq_batch_dist_pen_impl(
        cnt, n_in, eq_in, p_base, p_hi_u, wxa, inv_xmin, has_pen, kn_b, hole_p, h_scale, h_floor,
        en, inv_en, high_prof, sqrt_en, env_beta, d_out, p_out,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn fq_batch_dist_pen_avx2(
    cnt: i32,
    n_in: &[f32],
    eq_in: &[f32],
    p_base: f32,
    p_hi_u: f32,
    wxa: f32,
    inv_xmin: f32,
    has_pen: i32,
    kn_b: f32,
    hole_p: f32,
    h_scale: f32,
    h_floor: f32,
    en: f32,
    inv_en: f32,
    high_prof: i32,
    sqrt_en: f32,
    env_beta: f32,
    d_out: &mut [f32],
    p_out: &mut [f32],
) {
    fq_batch_dist_pen_impl(
        cnt, n_in, eq_in, p_base, p_hi_u, wxa, inv_xmin, has_pen, kn_b, hole_p, h_scale, h_floor,
        en, inv_en, high_prof, sqrt_en, env_beta, d_out, p_out,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2")]
unsafe fn fq_batch_dist_pen_avx512(
    cnt: i32,
    n_in: &[f32],
    eq_in: &[f32],
    p_base: f32,
    p_hi_u: f32,
    wxa: f32,
    inv_xmin: f32,
    has_pen: i32,
    kn_b: f32,
    hole_p: f32,
    h_scale: f32,
    h_floor: f32,
    en: f32,
    inv_en: f32,
    high_prof: i32,
    sqrt_en: f32,
    env_beta: f32,
    d_out: &mut [f32],
    p_out: &mut [f32],
) {
    fq_batch_dist_pen_impl(
        cnt, n_in, eq_in, p_base, p_hi_u, wxa, inv_xmin, has_pen, kn_b, hole_p, h_scale, h_floor,
        en, inv_en, high_prof, sqrt_en, env_beta, d_out, p_out,
    )
}

#[inline(always)]
fn fq_batch_dist_pen_impl(
    cnt: i32,
    n_in: &[f32],
    eq_in: &[f32],
    p_base: f32,
    p_hi_u: f32,
    wxa: f32,
    inv_xmin: f32,
    has_pen: i32,
    kn_b: f32,
    hole_p: f32,
    h_scale: f32,
    h_floor: f32,
    en: f32,
    inv_en: f32,
    high_prof: i32,
    sqrt_en: f32,
    env_beta: f32,
    d_out: &mut [f32],
    p_out: &mut [f32],
) {
    let use_env = env_beta > 0.0f32 && en > 0.0f32;
    let cnt = cnt as usize;
    let rows = n_in[..cnt]
        .iter()
        .zip(&eq_in[..cnt])
        .zip(&mut d_out[..cnt])
        .zip(&mut p_out[..cnt]);
    for (((&n_v, &eqv), d_slot), p_slot) in rows {
        let mut nv = n_v;
        if use_env {
            let d = sqrt_en - Max(0.0f32, eqv).sqrt();
            let mut n_env = d * d * if eqv > en { 2.5f32 } else { 1.0f32 };
            if high_prof != 0 && d > 0.0f32 {
                n_env = n_env + 0.72f32 * (d * sqrt_en - n_env);
            }
            nv = (1.0f32 - env_beta) * nv + env_beta * n_env;
        }
        *d_slot = fq_dist_fast(p_base, p_hi_u, wxa, nv, inv_xmin);
        *p_slot = if has_pen != 0 {
            fq_hole_pen_fast(kn_b, hole_p, h_scale, h_floor, eqv, en, inv_en)
        } else {
            0.0f32
        };
    }
}

/// Port of `fq_dist_hi()` (flame_quant.h:2623-2637): distortion
/// of a band, `(noise / xmin) ^ p` weighted by `xmin ^ alpha`
/// (passed in as `xmin_alpha`).
pub fn fq_dist_hi(fp: &FlameParams, p_hi: f32, noise: f32, xmin: f32, xmin_alpha: f32) -> f32 {
    if noise <= 0.0f32 {
        return 0.0f32;
    }
    let x = noise / xmin;
    let pe = if p_hi > 0.0f32 && x > 1.0f32 {
        p_hi
    } else {
        fp.p
    };
    let mut d = if pe == 1.0f32 { x } else { fq_fast_powf(x, pe) };
    if fp.alpha != 0.0f32 {
        d *= xmin_alpha;
    }
    d
}

/// Port of `fq_hole_pen_k()` (flame_quant.h:2639-2656): penalty,
/// in bits, for a band of `n` lines whose quantized energy is
/// `eq` instead of `en`.
pub fn fq_hole_pen_k(fp: &FlameParams, kappa: f32, eq: f32, en: f32, xmin: f32, n: i32) -> f32 {
    if kappa <= 0.0f32 || n <= 0 || en <= xmin || eq >= en {
        return 0.0f32;
    }
    let mut v;
    if eq <= en * 1e-3f32 {
        v = 1.0f32;
    } else {
        v = (3.0102999566f32 / fp.hole_db) * fq_fast_log2f(en / eq);
        if v > 1.0f32 {
            v = 1.0f32;
        }
    }
    if fp.hole_p != 1.0f32 {
        v = fq_fast_powf(v, fp.hole_p);
    }
    kappa * n as f32 * v
}

/// Port of `fq_hole_pen()` (flame_quant.h:2658-2662).
pub fn fq_hole_pen(fp: &FlameParams, eq: f32, en: f32, xmin: f32, n: i32) -> f32 {
    fq_hole_pen_k(fp, fp.kappa, eq, en, xmin, n)
}

/// Port of `fq_bark()` (flame_quant.h:2664-2668): frequency in
/// Hz to Bark.
pub fn fq_bark(f: f32) -> f32 {
    13.0f32 * (0.00076f32 * f).atan() + 3.5f32 * ((f / 7500.0f32) * (f / 7500.0f32)).atan()
}

/// Port of `fq_erb_scaled()` (flame_quant.h:2670-2675):
/// Glasberg-Moore ERB rate scaled to match Bark range [0..24]
/// over 0..22 kHz.
pub fn fq_erb_scaled(f: f32) -> f32 {
    12.2f32 * (1.0f32 + 0.00437f32 * f).log10()
}

/// Port of `fq_band_weight()` (flame_quant.h:2677-2698).
pub fn fq_band_weight(fp: &FlameParams, lo: f32, hi_clip: f32, is_short: i32) -> f32 {
    let db = fq_bark(hi_clip) - fq_bark(lo);
    let mut w = db;
    let fc = 0.5f32 * (lo + hi_clip);
    if fp.erb_mix != 0.0f32 {
        let de = fq_erb_scaled(hi_clip) - fq_erb_scaled(lo);
        w = (1.0f32 - fp.erb_mix) * db + fp.erb_mix * de;
    }
    if is_short != 0 {
        w *= 1.0f32 / 3.0f32;
    }
    if fp.tilt != 0.0f32 {
        w *= (Max(fq_bark(fc), 0.5f32) * 0.1f32).powf(fp.tilt);
    }
    if fp.mid_boost != 0.0f32 && fc > 20.0f32 {
        // Smooth Gaussian dB boost centered at 2.5 kHz (sigma =
        // 1.1 octaves -> 1-5 kHz)
        let oct = (fc * (1.0f32 / 2500.0f32)).log2();
        let g = (-0.5f32 * (oct * oct) * (1.0f32 / (1.1f32 * 1.1f32))).exp();
        w *= 10.0f32.powf(0.1f32 * fp.mid_boost * g);
    }
    w
}

/// Port of `fq_quant_band()` (flame_quant.h:2700-2719):
/// quantizes one band at step `s` with the rounding offset
/// scaled by `rho`; returns the largest value, or -1 on
/// overflow.
pub fn fq_quant_band(xp: &[FLOAT], n: i32, s: i32, rho: f32, ix: &mut [i32]) -> i32 {
    let istep = fq_tables().fq_istep[(s + FQ_SOFF) as usize];
    let adj = &*adj43;
    let mut mx = 0;
    for i in 0..n {
        let i = i as usize;
        let x = xp[i] * istep;
        if x > 8190.0f32 {
            return -1;
        }
        let q = x as i32;
        let q = (x + rho * adj[q as usize]) as i32;
        ix[i] = q;
        if q > mx {
            mx = q;
        }
    }
    mx
}

/// Port of `fq_quant_band_fits()` (flame_quant.h:2721-2735): the
/// same for a band that is known not to overflow at this step.
pub fn fq_quant_band_fits(xp: &[FLOAT], n: i32, s: i32, ix: &mut [i32]) -> i32 {
    let istep = fq_tables().fq_istep[(s + FQ_SOFF) as usize];
    let adj = &*adj43;
    let mut mx = 0;
    for i in 0..n {
        let i = i as usize;
        let x = xp[i] * istep;
        let q = x as i32;
        let q = (x + 1.0f32 * adj[q as usize]) as i32;
        ix[i] = q;
        mx = if q > mx { q } else { mx };
    }
    mx
}

/// Port of `fq_quant_noise_fits()` (flame_quant.h:2737-2991,
/// scalar path 2942-2991): fused quantize + noise + quantized
/// energy for a band known not to overflow (variant v0). `mxp`
/// only feeds the NEON path and is unused here, as in C.
pub fn fq_quant_noise_fits(
    xp: &[FLOAT],
    ax: &[f32],
    n: i32,
    s: i32,
    mxp: f32,
    ix: &mut [i32],
    noise_out: &mut f32,
    eq_out: &mut f32,
) -> i32 {
    let t = fq_tables();
    let istep = t.fq_istep[(s + FQ_SOFF) as usize];
    let step = t.fq_step[(s + FQ_SOFF) as usize];
    let adj = &*adj43;
    let pow_ = &*pow43;
    let _ = mxp;
    // Chunked iterators over exact-length slices: same arithmetic
    // and accumulation order as the C unrolled loops, but the
    // compiler can drop per-element bounds checks.
    let n = n as usize;
    let xp = &xp[..n];
    let ax = &ax[..n];
    let ix = &mut ix[..n];
    let mut mx = 0i32;
    let mut noise0 = 0.0f32;
    let mut noise1 = 0.0f32;
    let mut eq0 = 0.0f32;
    let mut eq1 = 0.0f32;
    let mut xp_chunks = xp.chunks_exact(4);
    let mut ax_chunks = ax.chunks_exact(4);
    let mut ix_chunks = ix.chunks_exact_mut(4);
    for ((xc, ac), ic) in (&mut xp_chunks).zip(&mut ax_chunks).zip(&mut ix_chunks) {
        let x0 = xc[0] * istep;
        let x1 = xc[1] * istep;
        let x2 = xc[2] * istep;
        let x3 = xc[3] * istep;
        let q0 = (x0 + adj[x0 as i32 as usize]) as i32;
        let q1 = (x1 + adj[x1 as i32 as usize]) as i32;
        let q2 = (x2 + adj[x2 as i32 as usize]) as i32;
        let q3 = (x3 + adj[x3 as i32 as usize]) as i32;
        let qv0 = pow_[q0 as usize] * step;
        let qv1 = pow_[q1 as usize] * step;
        let qv2 = pow_[q2 as usize] * step;
        let qv3 = pow_[q3 as usize] * step;
        let t0 = ac[0] - qv0;
        let t1 = ac[1] - qv1;
        let t2 = ac[2] - qv2;
        let t3 = ac[3] - qv3;
        ic[0] = q0;
        ic[1] = q1;
        ic[2] = q2;
        ic[3] = q3;
        mx = if q0 > mx { q0 } else { mx };
        mx = if q1 > mx { q1 } else { mx };
        mx = if q2 > mx { q2 } else { mx };
        mx = if q3 > mx { q3 } else { mx };
        noise0 += t0 * t0 + t2 * t2;
        noise1 += t1 * t1 + t3 * t3;
        eq0 += qv0 * qv0 + qv2 * qv2;
        eq1 += qv1 * qv1 + qv3 * qv3;
    }
    let xp = xp_chunks.remainder();
    let ax = ax_chunks.remainder();
    let ix = ix_chunks.into_remainder();
    let mut i = 0usize;
    while i + 1 < xp.len() {
        let x0 = xp[i] * istep;
        let x1 = xp[i + 1] * istep;
        let q0 = (x0 + adj[x0 as i32 as usize]) as i32;
        let q1 = (x1 + adj[x1 as i32 as usize]) as i32;
        let qv0 = pow_[q0 as usize] * step;
        let qv1 = pow_[q1 as usize] * step;
        let t0 = ax[i] - qv0;
        let t1 = ax[i + 1] - qv1;
        ix[i] = q0;
        ix[i + 1] = q1;
        mx = if q0 > mx { q0 } else { mx };
        mx = if q1 > mx { q1 } else { mx };
        noise0 += t0 * t0;
        noise1 += t1 * t1;
        eq0 += qv0 * qv0;
        eq1 += qv1 * qv1;
        i += 2;
    }
    if i < xp.len() {
        let x0 = xp[i] * istep;
        let q0 = (x0 + adj[x0 as i32 as usize]) as i32;
        let qv0 = pow_[q0 as usize] * step;
        let t0 = ax[i] - qv0;
        ix[i] = q0;
        mx = if q0 > mx { q0 } else { mx };
        noise0 += t0 * t0;
        eq0 += qv0 * qv0;
    }
    *noise_out = noise0 + noise1;
    *eq_out = eq0 + eq1;
    mx
}

/// Port of `fq_quant_noise_one()` (flame_quant.h:2993-3265,
/// scalar path 3233-3265): fused single dead-zone quantization
/// plus noise and eq. The scalar C always returns -1 (the NEON path
/// can return a bit count); `mxp` is unused here, as in C.
pub fn fq_quant_noise_one(
    xp: &[FLOAT],
    ax: &[f32],
    n: i32,
    s: i32,
    mxp: f32,
    rhoa: f32,
    ix0: &[i32],
    ixa: &mut [i32],
    mxa: &mut i32,
    same_out: &mut i32,
    noise_out: &mut f32,
    eq_out: &mut f32,
) -> i32 {
    let t = fq_tables();
    let istep = t.fq_istep[(s + FQ_SOFF) as usize];
    let step = t.fq_step[(s + FQ_SOFF) as usize];
    let adj = &*adj43;
    let pow_ = &*pow43;
    let _ = mxp;
    let mut i = 0i32;
    let mut ma = 0i32;
    let mut d0a = 0i32;
    let mut noise0 = 0.0f32;
    let mut noise1 = 0.0f32;
    let mut eq0 = 0.0f32;
    let mut eq1 = 0.0f32;
    while i + 1 < n {
        let i0 = i as usize;
        let x0 = xp[i0] * istep;
        let x1 = xp[i0 + 1] * istep;
        let a0 = (x0 + rhoa * adj[x0 as i32 as usize]) as i32;
        let a1 = (x1 + rhoa * adj[x1 as i32 as usize]) as i32;
        let qv0 = pow_[a0 as usize] * step;
        let qv1 = pow_[a1 as usize] * step;
        let t0 = ax[i0] - qv0;
        let t1 = ax[i0 + 1] - qv1;
        ixa[i0] = a0;
        ixa[i0 + 1] = a1;
        ma = if a0 > ma { a0 } else { ma };
        ma = if a1 > ma { a1 } else { ma };
        d0a |= (a0 ^ ix0[i0]) | (a1 ^ ix0[i0 + 1]);
        noise0 += t0 * t0;
        noise1 += t1 * t1;
        eq0 += qv0 * qv0;
        eq1 += qv1 * qv1;
        i += 2;
    }
    if i < n {
        let i0 = i as usize;
        let x0 = xp[i0] * istep;
        let a0 = (x0 + rhoa * adj[x0 as i32 as usize]) as i32;
        let qv0 = pow_[a0 as usize] * step;
        let t0 = ax[i0] - qv0;
        ixa[i0] = a0;
        ma = if a0 > ma { a0 } else { ma };
        d0a |= a0 ^ ix0[i0];
        noise0 += t0 * t0;
        eq0 += qv0 * qv0;
    }
    *mxa = ma;
    *same_out = if d0a == 0 { 1 } else { 0 };
    *noise_out = noise0 + noise1;
    *eq_out = eq0 + eq1;
    -1
}

/// Port of `fq_quant_band_two()` (flame_quant.h:3267-3358,
/// scalar path 3337-3358): dead-zone quantization for both
/// `rhoa` and `rhob`; `same` receives [a==ix0, b==ix0, a==b].
/// `mxp` is unused here, as in C.
pub fn fq_quant_band_two(
    xp: &[FLOAT],
    n: i32,
    s: i32,
    mxp: f32,
    rhoa: f32,
    rhob: f32,
    ix0: &[i32],
    ixa: &mut [i32],
    ixb: &mut [i32],
    mxa: &mut i32,
    mxb: &mut i32,
    same: &mut [i32],
) {
    let istep = fq_tables().fq_istep[(s + FQ_SOFF) as usize];
    let adj = &*adj43;
    let _ = mxp;
    let mut ma = 0i32;
    let mut mb = 0i32;
    let mut d0a = 0i32;
    let mut d0b = 0i32;
    let mut dab = 0i32;
    for i in 0..n {
        let i = i as usize;
        let x = xp[i] * istep;
        let t = adj[x as i32 as usize];
        let a = (x + rhoa * t) as i32;
        let b = (x + rhob * t) as i32;
        ixa[i] = a;
        ixb[i] = b;
        ma = if a > ma { a } else { ma };
        mb = if b > mb { b } else { mb };
        d0a |= a ^ ix0[i];
        d0b |= b ^ ix0[i];
        dab |= a ^ b;
    }
    *mxa = ma;
    *mxb = mb;
    same[0] = if d0a == 0 { 1 } else { 0 };
    same[1] = if d0b == 0 { 1 } else { 0 };
    same[2] = if dab == 0 { 1 } else { 0 };
}

/// Port of `fq_noise_band_ax_mx()` (flame_quant.h:3360-3456,
/// scalar path 3435-3456): noise of a quantized band using
/// precomputed `ax[i] = fabsf(xr[i])`; also returns the energy
/// of the quantized band in `eq`. `mx` only feeds the NEON path
/// and is unused here, as in C.
pub fn fq_noise_band_ax_mx(ax: &[f32], ix: &[i32], n: i32, s: i32, mx: i32, eq: &mut f32) -> f32 {
    let step = fq_tables().fq_step[(s + FQ_SOFF) as usize];
    let pow_ = &*pow43;
    let _ = mx;
    let mut noise0 = 0.0f32;
    let mut noise1 = 0.0f32;
    let mut e0 = 0.0f32;
    let mut e1 = 0.0f32;
    let mut i = 0i32;
    while i + 1 < n {
        let i0 = i as usize;
        let q0 = pow_[ix[i0] as usize] * step;
        let q1 = pow_[ix[i0 + 1] as usize] * step;
        let t0 = ax[i0] - q0;
        let t1 = ax[i0 + 1] - q1;
        noise0 += t0 * t0;
        noise1 += t1 * t1;
        e0 += q0 * q0;
        e1 += q1 * q1;
        i += 2;
    }
    if i < n {
        let i0 = i as usize;
        let q0 = pow_[ix[i0] as usize] * step;
        let t0 = ax[i0] - q0;
        noise0 += t0 * t0;
        e0 += q0 * q0;
    }
    *eq = e0 + e1;
    noise0 + noise1
}

/// Port of `fq_noise_band_ax()` (flame_quant.h:3458-3462).
pub fn fq_noise_band_ax(ax: &[f32], ix: &[i32], n: i32, s: i32, eq: &mut f32) -> f32 {
    fq_noise_band_ax_mx(ax, ix, n, s, 99, eq)
}

/// Port of `fq_noise_band()` (flame_quant.h:3464-3479): noise of
/// a quantized band; also returns the energy of the quantized
/// band in `eq`.
pub fn fq_noise_band(xr: &[FLOAT], ix: &[i32], n: i32, s: i32, eq: &mut f32) -> f32 {
    let step = fq_tables().fq_step[(s + FQ_SOFF) as usize];
    let pow_ = &*pow43;
    let mut noise = 0.0f32;
    let mut e = 0.0f32;
    for i in 0..n {
        let i = i as usize;
        let q = pow_[ix[i] as usize] * step;
        let t = xr[i].abs() - q;
        noise += t * t;
        e += q * q;
    }
    *eq = e;
    noise
}

/// Port of `fq_preserve_energy_fast()` (flame_quant.h:
/// 3481-3667, scalar paths): fast energy-preserving rounding —
/// division-free threshold, O(n) single-pass argmax when
/// `need == 1`, incremental noise/eq. C's nullable `ax`,
/// `ix_out`, `raised_out`, `noise_io`, `eq_io` are `Option`s;
/// C's `ix_out == ix0` in-place case is `fq_preserve_energy`.
pub fn fq_preserve_energy_fast(
    fp: &FlameParams,
    xp: &[FLOAT],
    ax: Option<&[f32]>,
    n: i32,
    s: i32,
    en: f32,
    eq: f32,
    ix0: &[i32],
    mut ix_out: Option<&mut [i32]>,
    mut raised_out: Option<&mut [i32]>,
    noise_io: Option<&mut f32>,
    eq_io: Option<&mut f32>,
) -> i32 {
    let t = fq_tables();
    let step = t.fq_step[(s + FQ_SOFF) as usize];
    let step2 = step * step;
    let mut need = ((en - eq) / step2 + 0.5f32) as i32;
    let thresh = fp.tau * t.fq_step34[(s + FQ_SOFF) as usize];
    let mut cand_i = [0i32; SAMPLES_PER_GRANULE];
    let mut cand_x = [0.0f32; SAMPLES_PER_GRANULE];
    let mut nc = 0i32;
    let mut raised = 0i32;
    if need <= 0 || fp.tau <= 0.0f32 {
        return 0;
    }
    if need == 1 {
        let mut best_i = -1i32;
        let mut best_v = thresh;
        for i in 0..n {
            let i0 = i as usize;
            if ix0[i0] == 0 && xp[i0] >= best_v && (best_i < 0 || xp[i0] > best_v) {
                best_v = xp[i0];
                best_i = i;
            }
        }
        let _ = best_v;
        if best_i < 0 {
            return 0;
        }
        if let Some(ix_out) = ix_out {
            ix_out[..n as usize].copy_from_slice(&ix0[..n as usize]);
            ix_out[best_i as usize] = 1;
        }
        if let Some(raised_out) = raised_out {
            raised_out[0] = best_i;
        }
        if let (Some(ax), Some(noise_io), Some(eq_io)) = (ax, noise_io, eq_io) {
            let axi = ax[best_i as usize];
            let dn = (axi - step) * (axi - step) - axi * axi;
            *noise_io = Max(0.0f32, *noise_io + dn);
            *eq_io += step2;
        }
        return 1;
    }
    for i in 0..n {
        let i0 = i as usize;
        if ix0[i0] == 0 && xp[i0] >= thresh {
            cand_i[nc as usize] = i;
            cand_x[nc as usize] = xp[i0];
            nc += 1;
        }
    }
    if nc == 0 {
        return 0;
    }
    if let Some(ix_out) = ix_out.as_deref_mut() {
        ix_out[..n as usize].copy_from_slice(&ix0[..n as usize]);
    }
    if nc <= need {
        let mut dn = 0.0f32;
        for i in 0..nc {
            let bi = cand_i[i as usize];
            if let Some(ix_out) = ix_out.as_deref_mut() {
                ix_out[bi as usize] = 1;
            }
            if let Some(raised_out) = raised_out.as_deref_mut() {
                raised_out[i as usize] = bi;
            }
            if let Some(ax) = ax {
                let axi = ax[bi as usize];
                dn += (axi - step) * (axi - step) - axi * axi;
            }
        }
        if let (Some(noise_io), Some(eq_io)) = (noise_io, eq_io) {
            *noise_io = Max(0.0f32, *noise_io + dn);
            *eq_io += nc as f32 * step2;
        }
        return nc;
    }
    let mut dn = 0.0f32;
    while need > 0 {
        let mut best_k = 0i32;
        let mut best_v = cand_x[0];
        for i in 1..nc {
            if cand_x[i as usize] > best_v {
                best_v = cand_x[i as usize];
                best_k = i;
            }
        }
        let bi = cand_i[best_k as usize];
        if let Some(ix_out) = ix_out.as_deref_mut() {
            ix_out[bi as usize] = 1;
        }
        if let Some(raised_out) = raised_out.as_deref_mut() {
            raised_out[raised as usize] = bi;
        }
        if let Some(ax) = ax {
            let axi = ax[bi as usize];
            dn += (axi - step) * (axi - step) - axi * axi;
        }
        cand_i[best_k as usize] = cand_i[(nc - 1) as usize];
        cand_x[best_k as usize] = cand_x[(nc - 1) as usize];
        nc -= 1;
        raised += 1;
        need -= 1;
    }
    if let (Some(noise_io), Some(eq_io)) = (noise_io, eq_io) {
        *noise_io = Max(0.0f32, *noise_io + dn);
        *eq_io += raised as f32 * step2;
    }
    raised
}

/// Port of `fq_preserve_energy()` (flame_quant.h:3669-3673):
/// in-place variant; C passes `ix` as both `ix0` and `ix_out`,
/// here `ix` is snapshotted on the stack first.
pub fn fq_preserve_energy(
    fp: &FlameParams,
    xp: &[FLOAT],
    n: i32,
    s: i32,
    en: f32,
    eq: f32,
    ix: &mut [i32],
) -> i32 {
    let mut ix0 = [0i32; SAMPLES_PER_GRANULE];
    ix0[..n as usize].copy_from_slice(&ix[..n as usize]);
    fq_preserve_energy_fast(fp, xp, None, n, s, en, eq, &ix0, Some(ix), None, None, None)
}

/// Port of `fq_air_hash01()` (flame_quant.h:3681-3689):
/// deterministic hash of (seed, idx) to [0, 1).
pub fn fq_air_hash01(seed: u32, idx: i32) -> f32 {
    let mut x = seed ^ (idx as u32).wrapping_mul(2654435761u32);
    x ^= x >> 16;
    x = x.wrapping_mul(2246822519u32);
    x ^= x >> 13;
    (x & 0xFFFFu32) as f32 * (1.0f32 / 65536.0f32)
}

/// Port of `fq_air_quads_init()` (flame_quant.h:3702-3826,
/// scalar paths): group the band into count1 quads (aligned to
/// `band_start`), sort each quad descending, precompute dither,
/// and order quads by their largest line.
pub fn fq_air_quads_init(
    aq: &mut FqAirQuads,
    xp: &[FLOAT],
    n: i32,
    band_start: i32,
    air_seed: u32,
    air_dith_amt: f32,
    min_xp_cut: f32,
) {
    let off = band_start & 3;
    let use_d = air_dith_amt > 0.001f32;
    let mut ii = 0i32;
    let mut nq = 0i32;
    let mut max_xp = [0.0f32; SAMPLES_PER_GRANULE / 4 + 4];
    aq.has_dith = if use_d { 1 } else { 0 };
    while ii < n {
        let cnt = if ii == 0 && off != 0 {
            Min(4 - off, n)
        } else {
            Min(4, n - ii)
        };
        let mut vx = [0.0f32; 4];
        let mut vi = [0u16; 4];
        if cnt == 4
            && xp[ii as usize] < min_xp_cut
            && xp[(ii + 1) as usize] < min_xp_cut
            && xp[(ii + 2) as usize] < min_xp_cut
            && xp[(ii + 3) as usize] < min_xp_cut
        {
            ii += 4;
            continue;
        }
        let nq0 = nq as usize;
        aq.len[nq0] = cnt as u8;
        if cnt == 4 {
            vx[0] = xp[ii as usize];
            vi[0] = ii as u16;
            vx[1] = xp[(ii + 1) as usize];
            vi[1] = (ii + 1) as u16;
            vx[2] = xp[(ii + 2) as usize];
            vi[2] = (ii + 2) as u16;
            vx[3] = xp[(ii + 3) as usize];
            vi[3] = (ii + 3) as u16;
            // 5-comparator branchless-friendly sorting network (descending)
            if vx[0] < vx[1] {
                vx.swap(0, 1);
                vi.swap(0, 1);
            }
            if vx[2] < vx[3] {
                vx.swap(2, 3);
                vi.swap(2, 3);
            }
            if vx[0] < vx[2] {
                vx.swap(0, 2);
                vi.swap(0, 2);
            }
            if vx[1] < vx[3] {
                vx.swap(1, 3);
                vi.swap(1, 3);
            }
            if vx[1] < vx[2] {
                vx.swap(1, 2);
                vi.swap(1, 2);
            }
            aq.xp[nq0][0] = vx[0];
            aq.xp[nq0][1] = vx[1];
            aq.xp[nq0][2] = vx[2];
            aq.xp[nq0][3] = vx[3];
            aq.idx[nq0][0] = vi[0];
            aq.idx[nq0][1] = vi[1];
            aq.idx[nq0][2] = vi[2];
            aq.idx[nq0][3] = vi[3];
            if use_d {
                let d0 = 1.0f32
                    + air_dith_amt * (fq_air_hash01(air_seed, band_start + vi[0] as i32) - 0.5f32);
                let d1 = 1.0f32
                    + air_dith_amt * (fq_air_hash01(air_seed, band_start + vi[1] as i32) - 0.5f32);
                let d2 = 1.0f32
                    + air_dith_amt * (fq_air_hash01(air_seed, band_start + vi[2] as i32) - 0.5f32);
                let d3 = 1.0f32
                    + air_dith_amt * (fq_air_hash01(air_seed, band_start + vi[3] as i32) - 0.5f32);
                aq.dith[nq0][0] = d0;
                aq.dith[nq0][1] = d1;
                aq.dith[nq0][2] = d2;
                aq.dith[nq0][3] = d3;
                aq.xpd[nq0][0] = vx[0] * d0;
                aq.xpd[nq0][1] = vx[1] * d1;
                aq.xpd[nq0][2] = vx[2] * d2;
                aq.xpd[nq0][3] = vx[3] * d3;
            }
        } else {
            for m in 0..cnt {
                let v = xp[(ii + m) as usize];
                let id = (ii + m) as u16;
                let mut j = m;
                while j > 0 && aq.xp[nq0][(j - 1) as usize] < v {
                    aq.xp[nq0][j as usize] = aq.xp[nq0][(j - 1) as usize];
                    aq.idx[nq0][j as usize] = aq.idx[nq0][(j - 1) as usize];
                    j -= 1;
                }
                aq.xp[nq0][j as usize] = v;
                aq.idx[nq0][j as usize] = id;
            }
            for m in cnt..4 {
                aq.xp[nq0][m as usize] = -1.0f32;
                aq.idx[nq0][m as usize] = 0;
            }
            if use_d {
                for m in 0..cnt {
                    let dv = 1.0f32
                        + air_dith_amt
                            * (fq_air_hash01(
                                air_seed,
                                band_start + aq.idx[nq0][m as usize] as i32,
                            ) - 0.5f32);
                    aq.dith[nq0][m as usize] = dv;
                    aq.xpd[nq0][m as usize] = aq.xp[nq0][m as usize] * dv;
                }
                for m in cnt..4 {
                    aq.dith[nq0][m as usize] = 1.0f32;
                    aq.xpd[nq0][m as usize] = -1.0f32;
                }
            }
        }
        max_xp[nq0] = aq.xp[nq0][0];
        aq.ord[nq0] = nq as u8;
        ii += cnt;
        nq += 1;
    }
    aq.nq = nq;
    // Insertion-sort only (max_xp, ord) pairs (5 bytes vs 36-byte row copies!)
    for qi in 1..nq {
        let k0 = max_xp[qi as usize];
        if max_xp[(qi - 1) as usize] < k0 {
            let ko = aq.ord[qi as usize];
            let mut j = qi;
            while j > 0 && max_xp[(j - 1) as usize] < k0 {
                max_xp[j as usize] = max_xp[(j - 1) as usize];
                aq.ord[j as usize] = aq.ord[(j - 1) as usize];
                j -= 1;
            }
            max_xp[j as usize] = k0;
            aq.ord[j as usize] = ko;
        }
    }
}

/// Port of `fq_quant_air_c1_fast()` (flame_quant.h:3828-4426,
/// scalar paths): quad-clustered smooth count1 HF airiness
/// quantizer — clamps lines to |q| <= 1 and raises top zeroed
/// lines weighted by count1 4-tuple occupancy so diffuse HF
/// shimmer matches band energy. Returns 1 if any line is
/// nonzero, 0 if none, -1 on overflow. C's nullable `ix0_in`,
/// `aq_in`, `dith_mult`, `inv_xp`, `noise_out`, `eq_out`,
/// `bits_out` are `Option`s; C's `ix == ix0_in` pointer test is
/// the explicit `restore_ix` flag (see module docs). The C
/// `q_dt` scratch is never read on the scalar path and is
/// omitted.
pub fn fq_quant_air_c1_fast(
    xp: &[FLOAT],
    ax: &[f32],
    ix0_in: Option<&[i32]>,
    mx0_in: i32,
    noise0_in: f32,
    eq0_in: f32,
    aq_in: Option<&FqAirQuads>,
    dith_mult: Option<&[f32]>,
    inv_xp: Option<&[f32]>,
    n: i32,
    s: i32,
    band_start: i32,
    en: f32,
    target_frac: f32,
    thr_f: f32,
    quad_bias: f32,
    dither_seed: u32,
    dither_amt: f32,
    quad_dyn: i32,
    ix: &mut [i32],
    noise_out: Option<&mut f32>,
    eq_out: Option<&mut f32>,
    acc0_in: u64,
    last_nz0_in: i32,
    trim_rzero: i32,
    bits_out: Option<&mut i32>,
    restore_ix_flag: bool,
) -> i32 {
    let t = fq_tables();
    let istep = t.fq_istep[(s + FQ_SOFF) as usize];
    let step = t.fq_step[(s + FQ_SOFF) as usize];
    let _ = inv_xp;
    let step2 = step * step;
    let thr_min = thr_f * t.fq_step34[(s + FQ_SOFF) as usize];
    let mut eq: f32;
    let mut noise = 0.0f32;
    let mut i = 0i32;
    let mut nz = 0i32;
    let fast_bits = bits_out.is_some()
        && ix0_in.is_some()
        && mx0_in <= 1
        && (n & 1) == 0
        && (trim_rzero == 0 || (n & 3) == 0);
    let restore_ix = fast_bits && restore_ix_flag;
    let n4_fb = n & !3;
    let mut acc: u64 = if fast_bits {
        if mx0_in == 1 {
            acc0_in
        } else {
            (n4_fb >> 2) as u64 * t.fq_mx1_pack[0]
        }
    } else {
        0
    };
    let mut last_nz = if fast_bits {
        if mx0_in == 1 && last_nz0_in >= 0 {
            last_nz0_in
        } else {
            0
        }
    } else {
        0
    };
    let mut raised_rec = [0u16; SAMPLES_PER_GRANULE];
    let mut n_raised_rec = 0i32;
    let mut q_nz = [0u8; SAMPLES_PER_GRANULE / 4 + 4];
    let mut q_len = [0u8; SAMPLES_PER_GRANULE / 4 + 4];
    let mut q_pos = [0u8; SAMPLES_PER_GRANULE / 4 + 4];
    let mut q_sum = [0.0f32; SAMPLES_PER_GRANULE / 4 + 4];
    let mut q_idx = [[0u16; 4]; SAMPLES_PER_GRANULE / 4 + 4];
    let mut q_sc = [[0.0f32; 4]; SAMPLES_PER_GRANULE / 4 + 4];
    let mut n_zero = 0i32;

    // The raise-one-line block C repeats in three places: set
    // ix[bi] = 1, maintaining the packed Huffman accumulator.
    macro_rules! raise_bi {
        ($bi:expr) => {{
            let bi = $bi;
            if fast_bits {
                if restore_ix {
                    raised_rec[n_raised_rec as usize] = bi as u16;
                    n_raised_rec += 1;
                }
                if bi < n4_fb {
                    let q0 = (bi & !3) as usize;
                    acc -= t.fq_mx1_pack[((ix[q0] << 3)
                        | (ix[q0 + 1] << 2)
                        | (ix[q0 + 2] << 1)
                        | ix[q0 + 3]) as usize];
                    ix[bi as usize] = 1;
                    acc += t.fq_mx1_pack[((ix[q0] << 3)
                        | (ix[q0 + 1] << 2)
                        | (ix[q0 + 2] << 1)
                        | ix[q0 + 3]) as usize];
                    if q0 as i32 + 4 > last_nz {
                        last_nz = q0 as i32 + 4;
                    }
                } else {
                    ix[bi as usize] = 1;
                    last_nz = n;
                }
            } else {
                ix[bi as usize] = 1;
            }
        }};
    }

    if let Some(ix0_in) = ix0_in {
        if mx0_in <= 1 {
            if !restore_ix_flag {
                ix[..n as usize].copy_from_slice(&ix0_in[..n as usize]);
            }
            noise = noise0_in;
            eq = eq0_in;
            nz = if step2 > 0.0f32 {
                (eq0_in / step2 + 0.5f32) as i32
            } else {
                0
            };
        } else {
            while i < n {
                let q = if ix0_in[i as usize] != 0 { 1 } else { 0 };
                let qv = if q != 0 { step } else { 0.0f32 };
                let d = ax[i as usize] - qv;
                ix[i as usize] = q;
                nz += q;
                noise += d * d;
                i += 1;
            }
            eq = nz as f32 * step2;
        }
    } else {
        let a0 = adj43[0];
        for i in 0..n {
            let x = xp[i as usize] * istep;
            if x > 8190.0f32 {
                return -1;
            }
            let q = if x + a0 >= 1.0f32 { 1 } else { 0 };
            ix[i as usize] = q;
            if q != 0 {
                let d = ax[i as usize] - step;
                noise += d * d;
                nz += 1;
            } else {
                noise += ax[i as usize] * ax[i as usize];
            }
        }
        eq = nz as f32 * step2;
    }

    {
        let target_e = target_frac * en;
        let max_nz = (n * 3) / 4;
        let need = ((target_e - eq) / step2 + 0.5f32) as i32;
        if need == 1 && nz < max_nz && aq_in.is_some() && ix0_in.is_some() && mx0_in <= 1 {
            // Exact O(top_quads) single-pick fast path: zero array
            // copies, zero sorting, zero heap!
            let aq_in = match aq_in {
                Some(aq) => aq,
                None => return -1, // unreachable: checked above
            };
            let th_q1_xp = t.fq_qthr[0] * t.fq_step34[(s + FQ_SOFF) as usize];
            let nq = aq_in.nq;
            let use_qb = quad_bias > 0.001f32;
            let use_dith = dither_amt > 0.001f32;
            let has_d = aq_in.has_dith != 0;
            let qb_35 = 0.35f32 * quad_bias;
            let one_m_qb = 1.0f32 - qb_35;
            let qb_1 = 1.0f32 + quad_bias;
            let qb_2 = 1.0f32 + quad_bias * 1.25f32;
            let max_mul = (if use_qb { qb_2 } else { 1.0f32 })
                * (if use_dith {
                    1.0f32 + 0.5f32 * dither_amt
                } else {
                    1.0f32
                });
            let mut best_bi = -1i32;
            let mut best_sc = -1.0f32;
            for oi in 0..nq {
                let qi = aq_in.ord[oi as usize] as usize;
                let qx = &aq_in.xp[qi];
                let qid = &aq_in.idx[qi];
                if qx[0] < thr_min || (best_bi >= 0 && qx[0] * max_mul < best_sc) {
                    break;
                }
                let cnz = if qx[0] < th_q1_xp {
                    0
                } else {
                    (qx[0] >= th_q1_xp) as i32
                        + (qx[1] >= th_q1_xp) as i32
                        + (qx[2] >= th_q1_xp) as i32
                        + (qx[3] >= th_q1_xp) as i32
                };
                let cend = 1
                    + (qx[1] >= thr_min) as i32
                    + (qx[2] >= thr_min) as i32
                    + (qx[3] >= thr_min) as i32;
                if cend <= cnz {
                    continue;
                }
                if cnz > 0 {
                    let qb_nz = if use_qb {
                        if cnz >= 2 {
                            qb_2
                        } else {
                            qb_1
                        }
                    } else {
                        1.0f32
                    };
                    if use_dith && has_d {
                        let qxd = &aq_in.xpd[qi];
                        for m in cnz..cend {
                            let scv = qxd[m as usize] * qb_nz;
                            if scv > best_sc {
                                best_sc = scv;
                                best_bi = qid[m as usize] as i32;
                            }
                        }
                    } else {
                        let scv = qx[cnz as usize] * qb_nz;
                        if scv > best_sc {
                            best_sc = scv;
                            best_bi = qid[cnz as usize] as i32;
                        }
                    }
                } else {
                    let mut qsum_w = 0.0f32;
                    if use_qb {
                        let mut qs = qx[0];
                        if cend >= 2 {
                            qs += qx[1];
                            if cend >= 3 {
                                qs += qx[2];
                                if cend == 4 {
                                    qs += qx[3];
                                }
                            }
                        }
                        qsum_w = qb_35 * qs;
                    }
                    if use_dith && has_d {
                        let qdt = &aq_in.dith[qi];
                        for m in 0..cend {
                            let base = if use_qb {
                                one_m_qb * qx[m as usize] + qsum_w
                            } else {
                                qx[m as usize]
                            };
                            let scv = base * qdt[m as usize];
                            if scv > best_sc {
                                best_sc = scv;
                                best_bi = qid[m as usize] as i32;
                            }
                        }
                    } else {
                        let scv = if use_qb {
                            one_m_qb * qx[0] + qsum_w
                        } else {
                            qx[0]
                        };
                        if scv > best_sc {
                            best_sc = scv;
                            best_bi = qid[0] as i32;
                        }
                    }
                }
            }
            if best_bi >= 0 {
                raise_bi!(best_bi);
                noise += step2 - (2.0f32 * step) * ax[best_bi as usize];
                eq += step2;
                nz += 1;
            }
        } else if need > 0 && nz < max_nz {
            // Pre-sorted band quads fast path: fused scoring +
            // exact top-lim early break!
            let mut na = 0i32;
            let mut pre_scored = false;
            if let Some(aq_in) = aq_in {
                let th_q1_xp = t.fq_qthr[0] * t.fq_step34[(s + FQ_SOFF) as usize];
                let nq = aq_in.nq;
                let has_d = aq_in.has_dith != 0;
                let fast_cnz = ix0_in.is_some() && mx0_in <= 1;
                let use_qb = quad_bias > 0.001f32;
                let use_dith = dither_amt > 0.001f32;
                let qb_35 = 0.35f32 * quad_bias;
                let one_m_qb = 1.0f32 - qb_35;
                let qb_1 = 1.0f32 + quad_bias;
                let qb_2 = 1.0f32 + quad_bias * 1.25f32;
                let lim_cap = Min(need, max_nz - nz);
                let use_eb = lim_cap <= 16;
                let max_mul = (if use_qb { qb_2 } else { 1.0f32 })
                    * (if use_dith {
                        1.0f32 + 0.5f32 * dither_amt
                    } else {
                        1.0f32
                    });
                let mut top_v = [0.0f32; 16];
                let mut n_top = 0i32;
                pre_scored = true;
                for oi in 0..nq {
                    let qi = aq_in.ord[oi as usize] as usize;
                    let qx = &aq_in.xp[qi];
                    let qid = &aq_in.idx[qi];
                    if qx[0] < thr_min
                        || (use_eb
                            && n_top == lim_cap
                            && qx[0] * max_mul < top_v[(lim_cap - 1) as usize])
                    {
                        break;
                    }
                    let cnz = if qx[0] < th_q1_xp {
                        0
                    } else if fast_cnz {
                        (qx[0] >= th_q1_xp) as i32
                            + (qx[1] >= th_q1_xp) as i32
                            + (qx[2] >= th_q1_xp) as i32
                            + (qx[3] >= th_q1_xp) as i32
                    } else {
                        let mut c = (ix[qid[0] as usize] != 0) as i32
                            + (qx[1] >= th_q1_xp && ix[qid[1] as usize] != 0) as i32
                            + (qx[2] >= th_q1_xp && ix[qid[2] as usize] != 0) as i32
                            + (qx[3] >= th_q1_xp && ix[qid[3] as usize] != 0) as i32;
                        while c < aq_in.len[qi] as i32 && ix[qid[c as usize] as usize] != 0 {
                            c += 1;
                        }
                        c
                    };
                    let cend = 1
                        + (qx[1] >= thr_min) as i32
                        + (qx[2] >= thr_min) as i32
                        + (qx[3] >= thr_min) as i32;
                    let len = cend - cnz;
                    if len <= 0 {
                        continue;
                    }
                    {
                        let na0 = na as usize;
                        if cnz > 0 {
                            let qb_nz = if use_qb {
                                if cnz >= 2 {
                                    qb_2
                                } else {
                                    qb_1
                                }
                            } else {
                                1.0f32
                            };
                            if use_dith && has_d {
                                let qxd = &aq_in.xpd[qi];
                                for m in 0..len {
                                    q_idx[na0][m as usize] = qid[(cnz + m) as usize];
                                    q_sc[na0][m as usize] = qxd[(cnz + m) as usize] * qb_nz;
                                }
                            } else {
                                for m in 0..len {
                                    let mut scv = qx[(cnz + m) as usize] * qb_nz;
                                    q_idx[na0][m as usize] = qid[(cnz + m) as usize];
                                    if use_dith {
                                        scv *= match dith_mult {
                                            Some(dm) => dm[q_idx[na0][m as usize] as usize],
                                            None => {
                                                1.0f32
                                                    + dither_amt
                                                        * (fq_air_hash01(
                                                            dither_seed,
                                                            band_start
                                                                + q_idx[na0][m as usize] as i32,
                                                        ) - 0.5f32)
                                            }
                                        };
                                    }
                                    q_sc[na0][m as usize] = scv;
                                }
                            }
                        } else {
                            let mut qsum_w = 0.0f32;
                            if use_qb {
                                let mut qsum = qx[0];
                                if len >= 2 {
                                    qsum += qx[1];
                                    if len >= 3 {
                                        qsum += qx[2];
                                        if len == 4 {
                                            qsum += qx[3];
                                        }
                                    }
                                }
                                qsum_w = qb_35 * qsum;
                            }
                            if use_dith && has_d {
                                let qdt = &aq_in.dith[qi];
                                for m in 0..len {
                                    let base = if use_qb {
                                        one_m_qb * qx[m as usize] + qsum_w
                                    } else {
                                        qx[m as usize]
                                    };
                                    q_idx[na0][m as usize] = qid[m as usize];
                                    q_sc[na0][m as usize] = base * qdt[m as usize];
                                }
                            } else {
                                for m in 0..len {
                                    let mut scv = if use_qb {
                                        one_m_qb * qx[m as usize] + qsum_w
                                    } else {
                                        qx[m as usize]
                                    };
                                    q_idx[na0][m as usize] = qid[m as usize];
                                    if use_dith {
                                        scv *= match dith_mult {
                                            Some(dm) => dm[q_idx[na0][m as usize] as usize],
                                            None => {
                                                1.0f32
                                                    + dither_amt
                                                        * (fq_air_hash01(
                                                            dither_seed,
                                                            band_start
                                                                + q_idx[na0][m as usize] as i32,
                                                        ) - 0.5f32)
                                            }
                                        };
                                    }
                                    q_sc[na0][m as usize] = scv;
                                }
                            }
                        }
                        if use_dith && len > 1 {
                            for m in 1..len {
                                let vs = q_sc[na0][m as usize];
                                let vi = q_idx[na0][m as usize];
                                let mut j = m;
                                while j > 0 && q_sc[na0][(j - 1) as usize] < vs {
                                    q_sc[na0][j as usize] = q_sc[na0][(j - 1) as usize];
                                    q_idx[na0][j as usize] = q_idx[na0][(j - 1) as usize];
                                    j -= 1;
                                }
                                q_sc[na0][j as usize] = vs;
                                q_idx[na0][j as usize] = vi;
                            }
                        }
                        if use_eb {
                            let v0 = q_sc[na0][0];
                            if n_top < lim_cap {
                                let mut j = n_top;
                                n_top += 1;
                                while j > 0 && top_v[(j - 1) as usize] < v0 {
                                    top_v[j as usize] = top_v[(j - 1) as usize];
                                    j -= 1;
                                }
                                top_v[j as usize] = v0;
                            } else if v0 > top_v[(lim_cap - 1) as usize] {
                                let mut j = lim_cap - 1;
                                while j > 0 && top_v[(j - 1) as usize] < v0 {
                                    top_v[j as usize] = top_v[(j - 1) as usize];
                                    j -= 1;
                                }
                                top_v[j as usize] = v0;
                            } else if v0 < top_v[(lim_cap - 1) as usize] && n_zero >= lim_cap {
                                continue;
                            }
                        }
                    }
                    q_nz[na as usize] = cnz as u8;
                    q_len[na as usize] = len as u8;
                    q_pos[na as usize] = 0;
                    na += 1;
                    n_zero += len;
                }
            } else {
                let off = band_start & 3;
                let mut ii = 0i32;
                if off != 0 {
                    let e0 = Min(4 - off, n);
                    let mut cnz = 0i32;
                    let mut len = 0i32;
                    let mut qsum = 0.0f32;
                    while ii < e0 {
                        if ix[ii as usize] != 0 {
                            cnz += 1;
                        } else if xp[ii as usize] >= thr_min {
                            q_idx[na as usize][len as usize] = ii as u16;
                            q_sc[na as usize][len as usize] = xp[ii as usize];
                            qsum += xp[ii as usize];
                            len += 1;
                        }
                        ii += 1;
                    }
                    if len > 0 {
                        q_nz[na as usize] = cnz as u8;
                        q_len[na as usize] = len as u8;
                        q_pos[na as usize] = 0;
                        q_sum[na as usize] = qsum;
                        na += 1;
                        n_zero += len;
                    }
                }
                while ii + 4 <= n {
                    let q0v = ix[ii as usize];
                    let q1v = ix[(ii + 1) as usize];
                    let q2v = ix[(ii + 2) as usize];
                    let q3v = ix[(ii + 3) as usize];
                    let cnz = q0v + q1v + q2v + q3v;
                    let mut len = 0i32;
                    let mut qsum = 0.0f32;
                    if cnz != 4 {
                        if q0v == 0 && xp[ii as usize] >= thr_min {
                            q_idx[na as usize][len as usize] = ii as u16;
                            q_sc[na as usize][len as usize] = xp[ii as usize];
                            qsum += xp[ii as usize];
                            len += 1;
                        }
                        if q1v == 0 && xp[(ii + 1) as usize] >= thr_min {
                            q_idx[na as usize][len as usize] = (ii + 1) as u16;
                            q_sc[na as usize][len as usize] = xp[(ii + 1) as usize];
                            qsum += xp[(ii + 1) as usize];
                            len += 1;
                        }
                        if q2v == 0 && xp[(ii + 2) as usize] >= thr_min {
                            q_idx[na as usize][len as usize] = (ii + 2) as u16;
                            q_sc[na as usize][len as usize] = xp[(ii + 2) as usize];
                            qsum += xp[(ii + 2) as usize];
                            len += 1;
                        }
                        if q3v == 0 && xp[(ii + 3) as usize] >= thr_min {
                            q_idx[na as usize][len as usize] = (ii + 3) as u16;
                            q_sc[na as usize][len as usize] = xp[(ii + 3) as usize];
                            qsum += xp[(ii + 3) as usize];
                            len += 1;
                        }
                        if len > 0 {
                            q_nz[na as usize] = cnz as u8;
                            q_len[na as usize] = len as u8;
                            q_pos[na as usize] = 0;
                            q_sum[na as usize] = qsum;
                            na += 1;
                            n_zero += len;
                        }
                    }
                    ii += 4;
                }
                if ii < n {
                    let mut cnz = 0i32;
                    let mut len = 0i32;
                    let mut qsum = 0.0f32;
                    while ii < n {
                        if ix[ii as usize] != 0 {
                            cnz += 1;
                        } else if xp[ii as usize] >= thr_min {
                            q_idx[na as usize][len as usize] = ii as u16;
                            q_sc[na as usize][len as usize] = xp[ii as usize];
                            qsum += xp[ii as usize];
                            len += 1;
                        }
                        ii += 1;
                    }
                    if len > 0 {
                        q_nz[na as usize] = cnz as u8;
                        q_len[na as usize] = len as u8;
                        q_pos[na as usize] = 0;
                        q_sum[na as usize] = qsum;
                        na += 1;
                        n_zero += len;
                    }
                }
            }

            if n_zero > 0 {
                let lim = Min(need, Min(n_zero, max_nz - nz));
                if lim == n_zero {
                    // Raise ALL candidates directly: zero scoring,
                    // zero sorting, zero heap!
                    let mut sum_ax = 0.0f32;
                    for a in 0..na {
                        let len = q_len[a as usize] as i32;
                        for m in 0..len {
                            let bi = q_idx[a as usize][m as usize] as i32;
                            raise_bi!(bi);
                            sum_ax += ax[bi as usize];
                        }
                    }
                    noise += n_zero as f32 * step2 - (2.0f32 * step) * sum_ax;
                    eq += n_zero as f32 * step2;
                    nz += n_zero;
                } else {
                    let mut hq = [0i32; SAMPLES_PER_GRANULE / 4 + 4];
                    let mut hv = [0.0f32; SAMPLES_PER_GRANULE / 4 + 4];
                    let use_qb = quad_bias > 0.001f32;
                    let use_dith = dither_amt > 0.001f32;
                    let boost = 1.0f32 + quad_bias;
                    let qb_35 = 0.35f32 * quad_bias;
                    let qb_1 = 1.0f32 + quad_bias;
                    let qb_2 = 1.0f32 + quad_bias * 1.25f32;
                    if pre_scored {
                        for a in 0..na {
                            hq[a as usize] = a;
                            hv[a as usize] = q_sc[a as usize][0];
                        }
                    } else {
                        for a in 0..na {
                            let a0 = a as usize;
                            let len = q_len[a0] as i32;
                            if use_qb || use_dith {
                                let cnz = q_nz[a0] as i32;
                                let qsum_w = qb_35 * q_sum[a0];
                                let qb_nz = if cnz >= 2 { qb_2 } else { qb_1 };
                                let one_m_qb = 1.0f32 - qb_35;
                                for m in 0..len {
                                    let m0 = m as usize;
                                    let mut scv = q_sc[a0][m0];
                                    if use_qb {
                                        if cnz > 0 {
                                            scv *= qb_nz;
                                        } else {
                                            scv = one_m_qb * scv + qsum_w;
                                        }
                                    }
                                    if use_dith {
                                        // C's `aq_in && aq_in->has_dith`
                                        // arm reads q_dt, but aq_in
                                        // implies pre_scored, so it is
                                        // unreachable here.
                                        scv *= match dith_mult {
                                            Some(dm) => dm[q_idx[a0][m0] as usize],
                                            None => {
                                                1.0f32
                                                    + dither_amt
                                                        * (fq_air_hash01(
                                                            dither_seed,
                                                            band_start + q_idx[a0][m0] as i32,
                                                        ) - 0.5f32)
                                            }
                                        };
                                    }
                                    q_sc[a0][m0] = scv;
                                }
                            }
                            if use_dith || aq_in.is_none() {
                                for m in 1..len {
                                    let vs = q_sc[a0][m as usize];
                                    let vi = q_idx[a0][m as usize];
                                    let mut j = m;
                                    while j > 0 && q_sc[a0][(j - 1) as usize] < vs {
                                        q_sc[a0][j as usize] = q_sc[a0][(j - 1) as usize];
                                        q_idx[a0][j as usize] = q_idx[a0][(j - 1) as usize];
                                        j -= 1;
                                    }
                                    q_sc[a0][j as usize] = vs;
                                    q_idx[a0][j as usize] = vi;
                                }
                            }
                            hq[a0] = a;
                            hv[a0] = q_sc[a0][0];
                        }
                    }
                    // Build binary max-heap in O(na)
                    let mut p = (na >> 1) - 1;
                    while p >= 0 {
                        let mut cur = p;
                        let tq = hq[cur as usize];
                        let tv = hv[cur as usize];
                        loop {
                            let mut ch = (cur << 1) + 1;
                            if ch >= na {
                                break;
                            }
                            if ch + 1 < na && hv[(ch + 1) as usize] > hv[ch as usize] {
                                ch += 1;
                            }
                            if tv >= hv[ch as usize] {
                                break;
                            }
                            hq[cur as usize] = hq[ch as usize];
                            hv[cur as usize] = hv[ch as usize];
                            cur = ch;
                        }
                        hq[cur as usize] = tq;
                        hv[cur as usize] = tv;
                        p -= 1;
                    }
                    {
                        let mut sum_ax_h = 0.0f32;
                        for _p in 0..lim {
                            let qid_b = hq[0];
                            let pos = q_pos[qid_b as usize] as i32;
                            q_pos[qid_b as usize] = (pos + 1) as u8;
                            let bi = q_idx[qid_b as usize][pos as usize] as i32;
                            let rem = q_len[qid_b as usize] as i32 - (pos + 1);
                            raise_bi!(bi);
                            sum_ax_h += ax[bi as usize];
                            if rem == 0 {
                                na -= 1;
                                if na > 0 {
                                    let tq = hq[na as usize];
                                    let tv = hv[na as usize];
                                    let mut cur = 0i32;
                                    loop {
                                        let mut ch = (cur << 1) + 1;
                                        if ch >= na {
                                            break;
                                        }
                                        if ch + 1 < na && hv[(ch + 1) as usize] > hv[ch as usize] {
                                            ch += 1;
                                        }
                                        if tv >= hv[ch as usize] {
                                            break;
                                        }
                                        hq[cur as usize] = hq[ch as usize];
                                        hv[cur as usize] = hv[ch as usize];
                                        cur = ch;
                                    }
                                    hq[cur as usize] = tq;
                                    hv[cur as usize] = tv;
                                }
                            } else {
                                if quad_dyn != 0 && use_qb {
                                    let prev_nz = q_nz[qid_b as usize] as i32;
                                    q_nz[qid_b as usize] = (prev_nz + 1) as u8;
                                    if prev_nz == 0 {
                                        for m in (pos + 1)..(q_len[qid_b as usize] as i32) {
                                            q_sc[qid_b as usize][m as usize] *= boost;
                                        }
                                    }
                                }
                                let nv = q_sc[qid_b as usize][(pos + 1) as usize];
                                let mut cur = 0i32;
                                loop {
                                    let mut ch = (cur << 1) + 1;
                                    if ch >= na {
                                        break;
                                    }
                                    if ch + 1 < na && hv[(ch + 1) as usize] > hv[ch as usize] {
                                        ch += 1;
                                    }
                                    if nv >= hv[ch as usize] {
                                        break;
                                    }
                                    hq[cur as usize] = hq[ch as usize];
                                    hv[cur as usize] = hv[ch as usize];
                                    cur = ch;
                                }
                                hq[cur as usize] = qid_b;
                                hv[cur as usize] = nv;
                            }
                        }
                        noise += lim as f32 * step2 - (2.0f32 * step) * sum_ax_h;
                        eq += lim as f32 * step2;
                        nz += lim;
                    }
                }
            }
        }
    }
    if noise < 0.0f32 {
        noise = 0.0f32;
    }
    if let Some(noise_out) = noise_out {
        *noise_out = noise;
    }
    if let Some(eq_out) = eq_out {
        *eq_out = eq;
    }
    if let Some(bits_out) = bits_out {
        if nz == 0 {
            *bits_out = 0;
        } else if fast_bits {
            let acc_t = if trim_rzero != 0 && last_nz < n {
                acc - ((n - last_nz) >> 2) as u64 * t.fq_mx1_pack[0]
            } else {
                acc
            };
            let mut b0 = (acc_t & FQ_HMASK) as i32;
            let mut a1 = ((acc_t >> 21) & FQ_HMASK) as i32;
            let mut a2 = (acc_t >> 42) as i32;
            if n4_fb < n {
                let p = ((ix[n4_fb as usize] * 2 + ix[(n4_fb + 1) as usize]) * 4) as usize;
                b0 +=
                    ht[1].hlen[(ix[n4_fb as usize] * 2 + ix[(n4_fb + 1) as usize]) as usize] as i32;
                a1 += (t32l[p] as i32 + 1) / 2;
                a2 += (t33l[p] as i32 + 1) / 2;
            }
            let mn = if a2 < a1 { a2 } else { a1 };
            *bits_out = if mn < b0 { mn } else { b0 };
            if restore_ix {
                for rr in 0..n_raised_rec {
                    ix[raised_rec[rr as usize] as usize] = 0;
                }
            }
        } else {
            *bits_out = -1;
        }
    }
    if nz > 0 {
        1
    } else {
        0
    }
}

/// Port of `fq_quant_air_c1()` (flame_quant.h:4428-4438).
pub fn fq_quant_air_c1(
    xp: &[FLOAT],
    ax: &[f32],
    n: i32,
    s: i32,
    band_start: i32,
    en: f32,
    target_frac: f32,
    thr_f: f32,
    quad_bias: f32,
    dither_seed: u32,
    dither_amt: f32,
    quad_dyn: i32,
    ix: &mut [i32],
    noise_out: Option<&mut f32>,
    eq_out: Option<&mut f32>,
) -> i32 {
    fq_quant_air_c1_fast(
        xp,
        ax,
        None,
        99,
        0.0f32,
        0.0f32,
        None,
        None,
        None,
        n,
        s,
        band_start,
        en,
        target_frac,
        thr_f,
        quad_bias,
        dither_seed,
        dither_amt,
        quad_dyn,
        ix,
        noise_out,
        eq_out,
        0,
        -1,
        0,
        None,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_log2_exp2_pow_track_std() {
        for &x in &[0.001f32, 0.1, 0.5, 1.0, 1.5, 2.0, 7.25, 100.0, 8192.0] {
            let got = fq_fast_log2f(x);
            let want = x.log2();
            assert!((got - want).abs() < 1e-4, "log2({x}): {got} vs {want}");
        }
        for &x in &[-20.0f32, -1.5, 0.0, 0.5, 1.0, 3.25, 10.0, 60.0] {
            let got = fq_fast_exp2f(x);
            let want = x.exp2();
            assert!(
                (got / want - 1.0).abs() < 1e-4,
                "exp2({x}): {got} vs {want}"
            );
        }
        assert_eq!(fq_fast_exp2f(-200.0), 0.0);
        assert_eq!(fq_fast_powf(0.0, 2.0), 0.0);
        let got = fq_fast_powf(4.0, 0.5);
        assert!((got - 2.0).abs() < 1e-4, "powf(4, .5): {got}");
    }

    #[test]
    fn bark_erb_spot_values() {
        assert_eq!(fq_bark(0.0), 0.0);
        // 13*atan(0.76) + 3.5*atan((1000/7500)^2) = 8.510...
        assert!(
            (fq_bark(1000.0) - 8.510).abs() < 0.01,
            "{}",
            fq_bark(1000.0)
        );
        assert_eq!(fq_erb_scaled(0.0), 0.0);
        // 12.2*log10(1 + 4.37) = 8.906...
        assert!(
            (fq_erb_scaled(1000.0) - 8.906).abs() < 0.01,
            "{}",
            fq_erb_scaled(1000.0)
        );
        assert!(fq_bark(16000.0) > fq_bark(1000.0));
    }

    #[test]
    fn quant_band_at_unit_step() {
        // s = 210 gives fq_step = fq_istep = 1.
        let xp = [0.0f32, 0.4, 1.4, 2.6, 8.0];
        let mut ix = [0i32; 5];
        let mx = fq_quant_band(&xp, 5, 210, 1.0, &mut ix);
        assert_eq!(ix, [0, 0, 1, 3, 8]);
        assert_eq!(mx, 8);
        // Overflow: x > 8190 returns -1.
        let big = [9000.0f32];
        let mut ix1 = [0i32; 1];
        assert_eq!(fq_quant_band(&big, 1, 210, 1.0, &mut ix1), -1);
        // fits variant agrees where it does not overflow.
        let mut ix2 = [0i32; 5];
        assert_eq!(fq_quant_band_fits(&xp, 5, 210, &mut ix2), 8);
        assert_eq!(ix2, ix);
    }

    #[test]
    fn quant_noise_and_noise_band_agree() {
        let xp = [0.0f32, 0.4, 1.4, 2.6, 8.0, 0.9, 3.3];
        let ax: Vec<f32> = xp.iter().map(|v| v.abs()).collect();
        let mut ix = [0i32; 7];
        let (mut noise, mut eq) = (0.0f32, 0.0f32);
        let mx = fq_quant_noise_fits(&xp, &ax, 7, 210, 8.0, &mut ix, &mut noise, &mut eq);
        assert_eq!(mx, 8);
        let mut eq2 = 0.0f32;
        let noise2 = fq_noise_band(&xp, &ix, 7, 210, &mut eq2);
        assert!((noise - noise2).abs() < 1e-5, "{noise} vs {noise2}");
        assert!((eq - eq2).abs() < 1e-5, "{eq} vs {eq2}");
        let mut eq3 = 0.0f32;
        let noise3 = fq_noise_band_ax(&ax, &ix, 7, 210, &mut eq3);
        assert!((noise - noise3).abs() < 1e-5);
        assert!((eq - eq3).abs() < 1e-5);
    }

    #[test]
    fn dist_and_hole_pen_edges() {
        assert_eq!(fq_dist_fast(1.0, 0.0, 2.0, 0.0, 0.5), 0.0);
        assert_eq!(fq_dist_fast(1.0, 0.0, 2.0, 4.0, 0.5), 4.0);
        // eq >= en: no penalty; eq tiny: full kn.
        assert_eq!(fq_hole_pen_fast(3.0, 1.0, 0.1, 0.001, 10.0, 10.0, 0.1), 0.0);
        assert_eq!(fq_hole_pen_fast(3.0, 1.0, 0.1, 0.001, 0.0, 10.0, 0.1), 3.0);
        let mid = fq_hole_pen_fast(3.0, 1.0, 0.1, 0.001, 5.0, 10.0, 0.1);
        assert!(mid > 0.0 && mid < 3.0, "{mid}");
    }

    #[test]
    fn air_hash_and_quads() {
        let a = fq_air_hash01(12345, 7);
        assert_eq!(a, fq_air_hash01(12345, 7));
        assert!((0.0..1.0).contains(&a));
        assert_ne!(a, fq_air_hash01(12345, 8));

        let xp = [0.1f32, 0.9, 0.3, 0.5, 2.0, 0.2, 0.4, 0.6];
        let mut aq = FqAirQuads::default();
        fq_air_quads_init(&mut aq, &xp, 8, 0, 42, 0.0, 0.0);
        assert_eq!(aq.nq, 2);
        // Quad with max 2.0 sorts first in ord.
        let first = aq.ord[0] as usize;
        assert_eq!(aq.xp[first][0], 2.0);
        // Each quad is descending.
        for q in 0..aq.nq as usize {
            assert!(aq.xp[q][0] >= aq.xp[q][1]);
            assert!(aq.xp[q][1] >= aq.xp[q][2]);
            assert!(aq.xp[q][2] >= aq.xp[q][3]);
        }
    }

    #[test]
    fn preserve_energy_raises_largest_zero() {
        let fp = FlameParams {
            tau: 0.5,
            ..FlameParams::default()
        };
        // s = 210: step = step34 = 1, thresh = 0.5, need = 1.
        let xp = [0.6f32, 0.9, 0.1, 0.7];
        let mut ix = [0i32; 4];
        let raised = fq_preserve_energy(&fp, &xp, 4, 210, 1.0, 0.0, &mut ix);
        assert_eq!(raised, 1);
        assert_eq!(ix, [0, 1, 0, 0]);
    }
}
