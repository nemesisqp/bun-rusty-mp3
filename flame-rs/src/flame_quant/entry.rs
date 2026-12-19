//! Port of the last chunk of libmp3lame/flame_quant.h
//! (lines 13520-14774): band geometry, the masking model, HF
//! side folding, per-frame analysis (plain and the bidirectional
//! neural-lookahead prepare/finalize split), and
//! `flame_cbr_frame`, the entry point quantize.c calls once per
//! frame. The lookahead queue lives in `FqState` (module root);
//! frames are taken out of the ring buffer while analysed/written
//! and put back, because Rust cannot hold `&mut FqState` and
//! `&mut` one of its queued frames at once the way C pointers do.
//! The state transitions (head/count/built/hyst_done) are the C
//! ones, in the C order.
//!
//! The NEON/SSE variants elsewhere in flame_quant.h are not
//! ported (scalar twins only, bit-identical by construction in
//! the C); this chunk has no SIMD variants of its own.

use crate::api::{MpegMode, VbrMode};
use crate::bitstream::getframebits;
use crate::quantize::{init_outer_loop, init_xrpow, ms_convert, set_masking_lower};
use crate::quantize_pvt::{athAdjust, calc_xmin};
use crate::reservoir::{ResvAdjust, ResvFrameBegin, ResvFrameEnd};
use crate::tables::scfsi_band;
use crate::types::{
    FlameParams, GrInfo, IiiPsyRatio, LameInternalFlags, Max, Min, FLOAT, NORM_TYPE,
    SAMPLES_PER_GRANULE, SCALEFAC_SCFSI, SFBMAX, SHORT_TYPE,
};

use super::build::fq_build;
use super::frame::{fq_frame_points, fq_plan, fq_proxy_frame_batch};
use super::nn::{
    fq_db10, fq_high_profile, fq_nn_eval, fq_nn_mus_w, fq_tanhf, fq_w3_w, fq_w3_w_loaded, FqMusOut,
    FqUnivOut,
};
use super::quant::{fq_band_weight, fq_bark, fq_fast_exp2f, fq_fast_log2f};
use super::solve::fq_frame_solve;
use super::{FqFrame, FqGeom, FqState, FqW3Out, FQ_NS, FQ_NV, FQ_SIDEMASK_LOW};

/// C `MPG_MD_MS_LR` (encoder.h); `mode_ext` fields are plain
/// `int` in the ported structs, so the enum discriminant is
/// compared as `i32`.
const MPG_MD_MS_LR: i32 = crate::types::MpegChannelMode::MPG_MD_MS_LR as i32;
/// C `MPG_MD_LR_LR` (encoder.h); see `MPG_MD_MS_LR`.
const MPG_MD_LR_LR: i32 = crate::types::MpegChannelMode::MPG_MD_LR_LR as i32;

/// Port of `fq_geom_init()` (flame_quant.h:13520-13580): fill the
/// per-block-type band geometry and masking-spread tables for the
/// granule shape of `gi`.
pub fn fq_geom_init(gfc: &LameInternalFlags, fp: &FlameParams, gi: &GrInfo, g: &mut FqGeom) {
    let cfg = &gfc.cfg;
    let nb = gi.granule.psymax;
    let nl = gi.granule.psy_lmax;
    let nsf = gi.granule.sfbmax;
    let is_short = (gi.granule.block_type == SHORT_TYPE) as i32;
    let hz_l = cfg.samplerate_out as f32 / 1152.0f32;
    let hz_s = cfg.samplerate_out as f32 / 384.0f32;
    let lp_hz = if cfg.lowpass2 > 0.0 {
        0.5f32 * cfg.lowpass2 * cfg.samplerate_out as f32
    } else {
        0.0f32
    };
    let mut z = [0.0f32; SFBMAX];
    let mut win = [0i32; SFBMAX];
    let mut j = 0i32;
    for b in 0..nb {
        let n = gi.granule.width[b as usize];
        let (lo, hi);
        if b < nl {
            lo = j as f32 * hz_l;
            hi = (j + n) as f32 * hz_l;
            win[b as usize] = 0;
        } else {
            let sfb = gi.granule.sfb_smin + (b - nl) / 3;
            lo = gfc.scalefac_band.s[sfb as usize] as f32 * hz_s;
            hi = gfc.scalefac_band.s[(sfb + 1) as usize] as f32 * hz_s;
            win[b as usize] = 1 + (b - nl) % 3;
        }
        z[b as usize] = fq_bark(0.5f32 * (lo + hi));
        g.zb[b as usize] = z[b as usize];
        g.wz[b as usize] = fq_bark(hi) - fq_bark(lo);
        g.kap_mul[b as usize] = 1.0f32;
        let hi_clip = if lp_hz > 0.0f32 && hi > lp_hz {
            Max(lo, lp_hz)
        } else {
            hi
        };
        g.w_band[b as usize] = fq_band_weight(fp, lo, hi_clip, (is_short != 0 && b >= nl) as i32);
        // C computes fc = 0.5f * (lo + hi_clip) and discards it.
        let mut ne;
        if lp_hz > 0.0f32 && hi > lp_hz {
            ne = if hi_clip <= lo {
                0
            } else {
                Max(1, (n as f32 * (hi_clip - lo) / (hi - lo) + 0.5f32) as i32)
            };
        } else {
            ne = n;
        }
        if b >= nsf {
            ne = 0;
        }
        g.n_eff[b as usize] = ne;
        let mut r = (z[b as usize] - 18.0f32) / (23.5f32 - 18.0f32);
        r = Min(Max(r, 0.0f32), 1.0f32);
        g.hf[b as usize] = 10.0f32.powf(0.1f32 * fp.hf_offset * r);
        {
            let tr = (z[b as usize] - 21.4f32) / (24.2f32 - 21.4f32);
            g.sthf[b as usize] = Min(Max(tr, 0.0f32), 1.0f32);
        }
        j += n;
    }
    for b in 0..nb {
        for k in 0..nb {
            let dz = z[b as usize] - z[k as usize];
            let a = if dz >= 0.0 {
                fp.mask_up * dz
            } else {
                -fp.mask_lo * dz
            };
            // the windows of a short block do not mask each other here
            g.S[b as usize][k as usize] = if win[k as usize] == win[b as usize] && a < 80.0 {
                10.0f32.powf(-0.1f32 * a)
            } else {
                0.0f32
            };
        }
    }
    g.dp_lo = 0.0f32;
    g.dp_hi = 0.0f32;
    g.nb = nb;
    g.nsf = nsf;
    g.ready = 1;
}

/// Port of `fq_mask_model_ex()` (flame_quant.h:13582-13669):
/// blend the psy model's `l3_xmin` with FLAME's own spreading
/// mask model, optionally reporting per-band energy, tonality
/// and ATH for the neural features (C NULL out-pointers are
/// `None`; C only writes them for long bands, and only when
/// `en_out` is non-NULL — the three are written together).
pub fn fq_mask_model_ex(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    g: &mut FqGeom,
    gi: &GrInfo,
    l3_xmin: &mut [FLOAT],
    mut en_out: Option<&mut [f32; 22]>,
    mut ton_out: Option<&mut [f32; 22]>,
    mut ath_out: Option<&mut [f32; 22]>,
) {
    let cfg = &gfc.cfg;
    let nb = gi.granule.psymax;
    let nl = gi.granule.psy_lmax;
    let hz_l = cfg.samplerate_out as f32 / 1152.0f32;
    let hz_s = cfg.samplerate_out as f32 / 384.0f32;
    let mut en = [0.0f32; SFBMAX];
    let mut eg = [0.0f32; SFBMAX];
    let mut m_band = [0.0f32; SFBMAX]; // C `M`
    let mut ath = [0.0f32; SFBMAX];
    let mut sw = 0.0f32;
    let mut sd = 0.0f32;
    let mut c = 1.0f32;
    let mut j = 0i32;

    if g.ready == 0 || g.nb != nb || g.nsf != gi.granule.sfbmax {
        fq_geom_init(gfc, fp, gi, g);
    }
    // C dereferences gfc->ATH unconditionally inside the blend;
    // a missing ATH table skips the blend here (the hf_offset
    // scaling below still runs, as in C).
    if fp.mask_blend > 0.0 {
        if let Some(ath_t) = gfc.ATH.as_deref() {
            for b in 0..nb {
                let n = gi.granule.width[b as usize];
                let mut e = 0.0f32;
                let mut pk = 0.0f32;
                let mut ton = 0.0f32;
                let lf;
                for i in 0..n {
                    let x = gi.granule.xr[(j + i) as usize];
                    let x2 = x * x;
                    e += x2;
                    if x2 > pk {
                        pk = x2;
                    }
                }
                if b < nl {
                    lf = gfc.sv_qnt.longfact[b as usize];
                    ath[b as usize] = athAdjust(
                        ath_t.adjust_factor,
                        ath_t.l[b as usize],
                        ath_t.floor,
                        cfg.ATHfixpoint,
                    ) * lf;
                    if e > 1e-20f32 && n >= 4 {
                        // peak line over mean line: about 0.58 + ln(n)
                        // for noise, most of n for a tone
                        let rn = 0.58f32 + 0.69314718f32 * fq_fast_log2f(n as f32);
                        let rt = Max(0.7f32 * n as f32, rn * 1.3f32);
                        ton = fq_fast_log2f(pk * n as f32 / (e * rn)) / fq_fast_log2f(rt / rn);
                        ton = Min(Max(ton, 0.0f32), 1.0f32);
                    }
                    if let (Some(en_o), Some(ton_o), Some(ath_o)) =
                        (&mut en_out, &mut ton_out, &mut ath_out)
                    {
                        en_o[b as usize] = e;
                        ton_o[b as usize] = ton;
                        ath_o[b as usize] = ath[b as usize];
                    }
                } else {
                    let sfb = gi.granule.sfb_smin + (b - nl) / 3;
                    lf = gfc.sv_qnt.shortfact[sfb as usize];
                    ath[b as usize] = athAdjust(
                        ath_t.adjust_factor,
                        ath_t.s[sfb as usize],
                        ath_t.floor,
                        cfg.ATHfixpoint,
                    ) * lf;
                }
                en[b as usize] = e;
                eg[b as usize] = e * fq_fast_exp2f(-0.3321928095f32 * fp.mask_tonal * ton);
                m_band[b as usize] = lf; // for now
                j += n;
            }
            for b in 0..nb {
                let mut m = 0.0f32;
                for k in 0..nb {
                    m += g.S[b as usize][k as usize] * eg[k as usize];
                }
                m_band[b as usize] *= m;
                if en[b as usize] > ath[b as usize]
                    && l3_xmin[b as usize] < en[b as usize]
                    && m_band[b as usize] > 0.0
                {
                    sw += g.wz[b as usize];
                    sd += g.wz[b as usize]
                        * (fq_fast_log2f(l3_xmin[b as usize])
                            - fq_fast_log2f(Max(m_band[b as usize], ath[b as usize])));
                }
            }
            if sw > 0.0 {
                c = fq_fast_exp2f(sd / sw);
            }
            j = 0;
            for b in 0..nb {
                let n = gi.granule.width[b as usize];
                let fl;
                if b < nl {
                    fl = j as f32 * hz_l;
                } else {
                    fl = gfc.scalefac_band.s[(gi.granule.sfb_smin + (b - nl) / 3) as usize] as f32
                        * hz_s;
                }
                j += n;
                if en[b as usize] <= ath[b as usize] || l3_xmin[b as usize] >= en[b as usize] {
                    continue;
                }
                let mut x = Max(m_band[b as usize] * c, ath[b as usize]);
                x = fq_fast_exp2f(
                    (1.0f32 - fp.mask_blend) * fq_fast_log2f(l3_xmin[b as usize])
                        + fp.mask_blend * fq_fast_log2f(x),
                );
                if cfg.hf_masking_cap > 0.0
                    && fl >= cfg.hf_masking_cap_freq
                    && x > en[b as usize] * cfg.hf_masking_cap
                {
                    x = en[b as usize] * cfg.hf_masking_cap;
                }
                if x > en[b as usize] {
                    x = en[b as usize];
                }
                l3_xmin[b as usize] = x;
            }
        }
    }
    if fp.hf_offset != 0.0 {
        for b in 0..nb {
            l3_xmin[b as usize] *= g.hf[b as usize];
        }
    }
}

/// Port of `fq_mask_model()` (flame_quant.h:13671-13675): the
/// mask model without the neural-feature outputs.
pub fn fq_mask_model(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    g: &mut FqGeom,
    gi: &GrInfo,
    l3_xmin: &mut [FLOAT],
) {
    fq_mask_model_ex(gfc, fp, g, gi, l3_xmin, None, None, None);
}

/// Port of `fq_concentrate_texture()` (flame_quant.h:13677-13706):
/// two count1 quads span about 306 Hz; concentrate diffuse
/// high-band energy onto the stronger lines in each group before
/// the bit search, keeping each M/S component's energy and
/// skipping transients and isolated tones.
pub fn fq_concentrate_texture(gi: &mut GrInfo, strength: f32) {
    if gi.granule.block_type != NORM_TYPE || strength <= 0.0f32 {
        return;
    }
    let mut start = 176i32;
    while start < SAMPLES_PER_GRANULE as i32 {
        let mut energy = 0.0f32;
        let mut peak = 0.0f32;
        let mut kept = 0.0f32;
        for i in 0..8 {
            let x = gi.granule.xr[(start + i) as usize];
            energy += x * x;
            peak = Max(peak, x.abs());
        }
        if energy < 1e-20f32 || peak * peak > 0.65f32 * energy {
            start += 8;
            continue;
        }
        let threshold = strength * peak * Min(1.0f32, (start - 176) as f32 / 144.0f32);
        for i in 0..8 {
            let x = &mut gi.granule.xr[(start + i) as usize];
            *x = Max(0.0f32, x.abs() - threshold).copysign(*x);
            kept += *x * *x;
        }
        let gain = (energy / kept).sqrt();
        for i in 0..8 {
            gi.granule.xr[(start + i) as usize] *= gain;
        }
        start += 8;
    }
}

/// Port of `fq_hf_side_fold()` (flame_quant.h:13708-13762):
/// balance-gated HF side folding on an M/S granule pair (plus the
/// high-profile texture concentration), moving removed side
/// energy into the mid channel.
pub fn fq_hf_side_fold(gfc: &mut LameInternalFlags, st: &FqState, gr: i32) {
    if fq_high_profile(gfc) != 0 {
        let strength = 0.28f32 * Min(1.0f32, Max(0.0f32, (st.stereo_env - 0.002f32) / 0.035f32));
        fq_concentrate_texture(&mut gfc.l3_side.tt[gr as usize][0], strength);
        fq_concentrate_texture(&mut gfc.l3_side.tt[gr as usize][1], strength);
    }
    if gfc.cfg.channels_out != 2 || st.p.side_cut <= 0 || st.p.side_cut >= 22 {
        return;
    }
    if st.p.start_stop_fold != 0 {
        if gfc.l3_side.tt[gr as usize][0].granule.block_type == SHORT_TYPE
            || gfc.l3_side.tt[gr as usize][1].granule.block_type == SHORT_TYPE
        {
            return;
        }
    } else if gfc.l3_side.tt[gr as usize][0].granule.block_type != NORM_TYPE
        || gfc.l3_side.tt[gr as usize][1].granule.block_type != NORM_TYPE
    {
        return;
    }
    for b_tr in st.p.side_cut..22 {
        let ramp = Min(1.0f32, (b_tr - st.p.side_cut + 1) as f32 / 3.0f32);
        let s0 = gfc.scalefac_band.l[b_tr as usize];
        let s1 = if b_tr < 21 {
            gfc.scalefac_band.l[(b_tr + 1) as usize]
        } else {
            SAMPLES_PER_GRANULE as i32
        };
        let mut e_m = 0.0f32; // C eM
        let mut e_s = 0.0f32; // C eS
        let mut e_l = 0.0f32; // C eL
        let mut e_r = 0.0f32; // C eR
        for ii in s0..s1 {
            let xm = gfc.l3_side.tt[gr as usize][0].granule.xr[ii as usize];
            let xs = gfc.l3_side.tt[gr as usize][1].granule.xr[ii as usize];
            let xl = (xm + xs) * 0.70710678f32;
            let xr = (xm - xs) * 0.70710678f32;
            e_m += xm * xm;
            e_s += xs * xs;
            e_l += xl * xl;
            e_r += xr * xr;
        }
        if (e_l + e_r) <= 1e-20f32 || e_s <= 1e-20f32 {
            continue;
        }
        let bal = 2.0f32 * (e_l * e_r).sqrt() / (e_l + e_r);
        let g_side = 1.0f32 - ramp * (bal * bal);
        if g_side >= 0.999f32 {
            continue;
        }
        for ii in s0..s1 {
            gfc.l3_side.tt[gr as usize][1].granule.xr[ii as usize] *= g_side;
        }
        if e_m > 1e-20f32 {
            let removed_e = (1.0f32 - g_side * g_side) * e_s;
            let gm = Min((1.0f32 + removed_e / e_m).sqrt(), 1.41421356f32);
            for ii in s0..s1 {
                gfc.l3_side.tt[gr as usize][0].granule.xr[ii as usize] *= gm;
            }
        }
    }
}

/// Port of `fq_hf_side_fold_lr()` (flame_quant.h:13764-13816):
/// the same balance-gated HF side folding on an L/R granule
/// pair, via a virtual M/S rotation per band.
pub fn fq_hf_side_fold_lr(gfc: &mut LameInternalFlags, st: &FqState, gr: i32) {
    if gfc.cfg.channels_out != 2 || st.p.side_cut <= 0 || st.p.side_cut >= 22 {
        return;
    }
    if st.p.start_stop_fold != 0 {
        if gfc.l3_side.tt[gr as usize][0].granule.block_type == SHORT_TYPE
            || gfc.l3_side.tt[gr as usize][1].granule.block_type == SHORT_TYPE
        {
            return;
        }
    } else if gfc.l3_side.tt[gr as usize][0].granule.block_type != NORM_TYPE
        || gfc.l3_side.tt[gr as usize][1].granule.block_type != NORM_TYPE
    {
        return;
    }
    for b_tr in st.p.side_cut..22 {
        let ramp = Min(1.0f32, (b_tr - st.p.side_cut + 1) as f32 / 3.0f32);
        let s0 = gfc.scalefac_band.l[b_tr as usize];
        let s1 = if b_tr < 21 {
            gfc.scalefac_band.l[(b_tr + 1) as usize]
        } else {
            SAMPLES_PER_GRANULE as i32
        };
        let mut e_m = 0.0f32; // C eM
        let mut e_s = 0.0f32; // C eS
        let mut e_l = 0.0f32; // C eL
        let mut e_r = 0.0f32; // C eR
        let mut gm = 1.0f32;
        for ii in s0..s1 {
            let xl = gfc.l3_side.tt[gr as usize][0].granule.xr[ii as usize];
            let xr = gfc.l3_side.tt[gr as usize][1].granule.xr[ii as usize];
            let xm = (xl + xr) * 0.70710678f32;
            let xs = (xl - xr) * 0.70710678f32;
            e_m += xm * xm;
            e_s += xs * xs;
            e_l += xl * xl;
            e_r += xr * xr;
        }
        if (e_l + e_r) <= 1e-20f32 || e_s <= 1e-20f32 {
            continue;
        }
        let bal = 2.0f32 * (e_l * e_r).sqrt() / (e_l + e_r);
        let g_side = 1.0f32 - ramp * (bal * bal);
        if g_side >= 0.999f32 {
            continue;
        }
        if e_m > 1e-20f32 {
            let removed_e = (1.0f32 - g_side * g_side) * e_s;
            gm = Min((1.0f32 + removed_e / e_m).sqrt(), 1.41421356f32);
        }
        for ii in s0..s1 {
            let xl = gfc.l3_side.tt[gr as usize][0].granule.xr[ii as usize];
            let xr = gfc.l3_side.tt[gr as usize][1].granule.xr[ii as usize];
            let xm = (xl + xr) * (0.70710678f32 * gm);
            let xs = (xl - xr) * (0.70710678f32 * g_side);
            gfc.l3_side.tt[gr as usize][0].granule.xr[ii as usize] = (xm + xs) * 0.70710678f32;
            gfc.l3_side.tt[gr as usize][1].granule.xr[ii as usize] = (xm - xs) * 0.70710678f32;
        }
    }
}

/// Port of `fq_analyze_units()` (flame_quant.h:13818-13925):
/// analyse one frame into `f`'s units in one pass (the
/// non-neural path): M/S conversion and side folding, masking
/// thresholds, mask model, side masking, hysteresis bookkeeping
/// and `fq_build` per granule/channel. The granule is copied out
/// of `gfc.l3_side` and back because `calc_xmin` takes both
/// `&LameInternalFlags` and `&mut GrInfo`.
pub fn fq_analyze_units(
    gfc: &mut LameInternalFlags,
    st: &mut FqState,
    f: &mut FqFrame,
    ratio: &[[IiiPsyRatio; 2]; 2],
    mode_ext: i32,
) {
    let orig_hfcap = gfc.cfg.hf_masking_cap;
    let mut l3_xmin = [0.0f32; SFBMAX];

    f.mode_ext = mode_ext;
    for gr in 0..gfc.cfg.mode_gr {
        if mode_ext == MPG_MD_MS_LR {
            ms_convert(&mut gfc.l3_side, gr);
            fq_hf_side_fold(gfc, st, gr);
        } else if st.p.rdo_ms >= 2 && gfc.cfg.channels_out == 2 {
            fq_hf_side_fold_lr(gfc, st, gr);
        }
        for ch in 0..gfc.cfg.channels_out {
            let mut gi = gfc.l3_side.tt[gr as usize][ch as usize];
            let is_side = (ch == 1 && mode_ext == MPG_MD_MS_LR) as i32;
            let sfb21_extra = gfc.sv_qnt.sfb21_extra;
            gfc.sv_qnt.sfb21_extra = 1;
            set_masking_lower(gfc, &gi, 0.0);
            init_outer_loop(gfc, &mut gi);
            let active = init_xrpow(gfc, &mut gi, &mut f.xrpow[gr as usize][ch as usize]);
            f.units[(gr * 2 + ch) as usize].active = active;
            if active != 0 {
                if is_side != 0 && st.p.side_hfcap != 0.0f32 {
                    gfc.cfg.hf_masking_cap = if st.p.side_hfcap > 0.0f32 {
                        0.0f32
                    } else {
                        10.0f32.powf(0.1f32 * st.p.side_hfcap)
                    };
                }
                let _ = calc_xmin(gfc, &ratio[gr as usize][ch as usize], &mut gi, &mut l3_xmin);
                {
                    let gm_idx = (gi.granule.block_type == SHORT_TYPE) as usize;
                    let r_sm = if !gfc.flame_ms_ener_ratio.is_empty() && gfc.cfg.channels_out == 2 {
                        gfc.flame_ms_ener_ratio[gr as usize]
                    } else {
                        0.0f32
                    };
                    let stereo_t = Min(Max((r_sm - 0.02f32) / 0.12f32, 0.0f32), 1.0f32);
                    let stereo_t_env =
                        Min(Max((st.stereo_env - 0.02f32) / 0.12f32, 0.0f32), 1.0f32);
                    let hf_db = st.p.hf_rolloff + st.p.stereo_hf * stereo_t;
                    if st.p.mask_blend > 0.0 || st.p.hf_offset != 0.0 {
                        fq_mask_model(gfc, &st.p, &mut st.geom[gm_idx], &gi, &mut l3_xmin);
                    } else if st.geom[gm_idx].ready == 0
                        || st.geom[gm_idx].nb != gi.granule.psymax
                        || st.geom[gm_idx].nsf != gi.granule.sfbmax
                    {
                        fq_geom_init(gfc, &st.p, &gi, &mut st.geom[gm_idx]);
                    }
                    if hf_db != 0.0f32 {
                        for b in 0..gi.granule.psymax {
                            if st.geom[gm_idx].sthf[b as usize] > 0.0f32 {
                                l3_xmin[b as usize] *=
                                    fq_db10(hf_db * st.geom[gm_idx].sthf[b as usize]);
                            }
                        }
                    }
                    if is_side != 0 {
                        // C reads the mid unit through a pointer; the
                        // fields it uses are copied out first.
                        let um_active = f.units[(gr * 2) as usize].active;
                        let um_nb = f.units[(gr * 2) as usize].nb;
                        let um_en = f.units[(gr * 2) as usize].en;
                        let nlow = if gi.granule.block_type != SHORT_TYPE {
                            8
                        } else {
                            12
                        };
                        if um_active != 0 && um_nb == gi.granule.psymax {
                            for b in 0..um_nb {
                                let sm = st.side_mask
                                    * (if b < nlow { FQ_SIDEMASK_LOW } else { 1.0f32 });
                                let t = sm * um_en[b as usize];
                                if l3_xmin[b as usize] < t {
                                    l3_xmin[b as usize] = t;
                                }
                            }
                        }
                    }
                    {
                        let mut cur_en_t = [0.0f32; SFBMAX];
                        let mut hyst_mask = 0u32;
                        if st.p.hyst != 0.0f32
                            && gi.granule.block_type != SHORT_TYPE
                            && st.geom[gm_idx].ready != 0
                        {
                            let mut jj_t = 0i32;
                            let nb_t = gi.granule.psymax;
                            for b_t in 0..nb_t {
                                let nw = gi.granule.width[b_t as usize];
                                let mut eb_t = 0.0f32;
                                for ii_t in 0..nw {
                                    let v = gi.granule.xr[(jj_t + ii_t) as usize];
                                    eb_t += v * v;
                                }
                                cur_en_t[b_t as usize] = eb_t;
                                jj_t += nw;
                            }
                            // which way the penalty moves is decided
                            // when the frame is written
                            // (flame_cbr_frame), from the granule
                            // written just before it
                            if st.prev_en_ok[ch as usize] != 0 {
                                let mut b_t = 0;
                                while b_t < nb_t && b_t < 22 {
                                    if st.geom[gm_idx].zb[b_t as usize] > 14.0f32
                                        && cur_en_t[b_t as usize] > l3_xmin[b_t as usize]
                                    {
                                        let pe = st.prev_en[ch as usize][b_t as usize];
                                        if fq_fast_log2f(
                                            (cur_en_t[b_t as usize] + 1e-12f32) / (pe + 1e-12f32),
                                        )
                                        .abs()
                                            < 1.5f32
                                        {
                                            hyst_mask |= 1u32 << b_t;
                                        }
                                    }
                                    b_t += 1;
                                }
                            }
                            st.prev_en[ch as usize][..nb_t as usize]
                                .copy_from_slice(&cur_en_t[..nb_t as usize]);
                            st.prev_en_ok[ch as usize] = 1;
                        } else if gi.granule.block_type == SHORT_TYPE {
                            st.prev_en_ok[ch as usize] = 0;
                        }
                        gfc.cfg.hf_masking_cap = orig_hfcap;
                        f.units[(gr * 2 + ch) as usize].frame_seed_u =
                            f.frame_seed_f.wrapping_add((gr * 2 + ch) as u32 * 37u32);
                        fq_build(
                            gfc,
                            &st.p,
                            Some(&st.geom[gm_idx]),
                            &gi,
                            &l3_xmin,
                            &f.xrpow[gr as usize][ch as usize],
                            &mut f.units[(gr * 2 + ch) as usize],
                            2.0f64.powf(f.l2_floor) as f32,
                            0,
                            is_side,
                            stereo_t_env,
                        );
                        f.units[(gr * 2 + ch) as usize].hyst_mask = hyst_mask;
                    }
                }
            }
            gfc.sv_qnt.sfb21_extra = sfb21_extra;
            gfc.l3_side.tt[gr as usize][ch as usize] = gi;
            f.tt[gr as usize][ch as usize] = gi;
        }
    }
    gfc.cfg.hf_masking_cap = orig_hfcap;
}

/// Port of `fq_prepare_frame()` (flame_quant.h:13935-14049),
/// stage 1 of the bidirectional 1-frame lookahead path (active
/// whenever nn_scale > 0): runs calc_xmin, ms_convert, mask
/// model and hf_rolloff on frame N and caches l3_xmin, cur_en,
/// tonal and ath inside the frame for `fq_finalize_frame`.
pub fn fq_prepare_frame(
    gfc: &mut LameInternalFlags,
    st: &mut FqState,
    f: &mut FqFrame,
    ratio: &[[IiiPsyRatio; 2]; 2],
    mode_ext: i32,
    resv_max: i32,
) {
    let orig_hfcap = gfc.cfg.hf_masking_cap;

    f.mode_ext = mode_ext;
    f.resv_max_f = resv_max;
    f.stereo_t_env_f = Min(Max((st.stereo_env - 0.02f32) / 0.12f32, 0.0f32), 1.0f32);
    f.built = 0;
    f.hyst_done = 0; // the tables are built afresh

    for gr in 0..gfc.cfg.mode_gr {
        f.r_sm_f[gr as usize] = if !gfc.flame_ms_ener_ratio.is_empty() && gfc.cfg.channels_out == 2
        {
            gfc.flame_ms_ener_ratio[gr as usize]
        } else {
            0.0f32
        };
        if mode_ext == MPG_MD_MS_LR {
            ms_convert(&mut gfc.l3_side, gr);
            fq_hf_side_fold(gfc, st, gr);
        } else if st.p.rdo_ms >= 2 && gfc.cfg.channels_out == 2 {
            fq_hf_side_fold_lr(gfc, st, gr);
        }
        f.virt_side_ok[gr as usize] = 0;
        if st.p.lr_side_nn != 0
            && mode_ext != MPG_MD_MS_LR
            && gfc.cfg.channels_out == 2
            && gfc.l3_side.tt[gr as usize][0].granule.block_type != SHORT_TYPE
            && gfc.l3_side.tt[gr as usize][1].granule.block_type != SHORT_TYPE
        {
            let mut jj_v = 0i32;
            for b_v in 0..22 {
                let s1 = if b_v < 21 {
                    gfc.scalefac_band.l[(b_v + 1) as usize]
                } else {
                    SAMPLES_PER_GRANULE as i32
                };
                let mut es_v = 0.0f32;
                while jj_v < s1 {
                    let d = (gfc.l3_side.tt[gr as usize][0].granule.xr[jj_v as usize]
                        - gfc.l3_side.tt[gr as usize][1].granule.xr[jj_v as usize])
                        * 0.70710678f32;
                    es_v += d * d;
                    jj_v += 1;
                }
                f.virt_side_f[gr as usize][b_v as usize] = es_v;
            }
            f.virt_side_ok[gr as usize] = 1;
        }
        for ch in 0..gfc.cfg.channels_out {
            let mut gi = gfc.l3_side.tt[gr as usize][ch as usize];
            let is_side = (ch == 1 && mode_ext == MPG_MD_MS_LR) as i32;
            let sfb21_extra = gfc.sv_qnt.sfb21_extra;
            gfc.sv_qnt.sfb21_extra = 1;
            set_masking_lower(gfc, &gi, 0.0);
            init_outer_loop(gfc, &mut gi);
            let active = init_xrpow(gfc, &mut gi, &mut f.xrpow[gr as usize][ch as usize]);
            f.units[(gr * 2 + ch) as usize].active = active;
            f.nb_f[gr as usize][ch as usize] = 0;
            if active != 0 {
                let gm_idx = (gi.granule.block_type == SHORT_TYPE) as usize;
                let stereo_t = Min(
                    Max((f.r_sm_f[gr as usize] - 0.02f32) / 0.12f32, 0.0f32),
                    1.0f32,
                );
                let hf_db = st.p.hf_rolloff + st.p.stereo_hf * stereo_t
                    - (if st.p.mus_nn_scale > 0.0f32 {
                        fq_nn_mus_w[1024] * st.p.mus_nn_scale * f.stereo_t_env_f
                    } else {
                        0.0f32
                    });
                if is_side != 0 && st.p.side_hfcap != 0.0f32 {
                    gfc.cfg.hf_masking_cap = if st.p.side_hfcap > 0.0f32 {
                        0.0f32
                    } else {
                        10.0f32.powf(0.1f32 * st.p.side_hfcap)
                    };
                }
                let want_nn_feat =
                    (gi.granule.block_type != SHORT_TYPE && gi.granule.psymax <= 22) as i32;
                let mut got_nn_feat = 0i32;
                let _ = calc_xmin(
                    gfc,
                    &ratio[gr as usize][ch as usize],
                    &mut gi,
                    &mut f.saved_xmin[gr as usize][ch as usize],
                );
                if st.p.mask_blend > 0.0 || st.p.hf_offset != 0.0 {
                    if want_nn_feat != 0
                        && st.p.mask_blend > 0.0
                        && gi.granule.psy_lmax >= gi.granule.psymax
                    {
                        fq_mask_model_ex(
                            gfc,
                            &st.p,
                            &mut st.geom[gm_idx],
                            &gi,
                            &mut f.saved_xmin[gr as usize][ch as usize],
                            Some(&mut f.cur_en_f[gr as usize][ch as usize]),
                            Some(&mut f.tonal_f[gr as usize][ch as usize]),
                            Some(&mut f.ath_f[gr as usize][ch as usize]),
                        );
                        f.nb_f[gr as usize][ch as usize] = gi.granule.psymax;
                        got_nn_feat = 1;
                    } else {
                        fq_mask_model(
                            gfc,
                            &st.p,
                            &mut st.geom[gm_idx],
                            &gi,
                            &mut f.saved_xmin[gr as usize][ch as usize],
                        );
                    }
                } else if st.geom[gm_idx].ready == 0
                    || st.geom[gm_idx].nb != gi.granule.psymax
                    || st.geom[gm_idx].nsf != gi.granule.sfbmax
                {
                    fq_geom_init(gfc, &st.p, &gi, &mut st.geom[gm_idx]);
                }
                if hf_db != 0.0f32 {
                    for b in 0..gi.granule.psymax {
                        if st.geom[gm_idx].sthf[b as usize] > 0.0f32 {
                            f.saved_xmin[gr as usize][ch as usize][b as usize] *=
                                fq_db10(hf_db * st.geom[gm_idx].sthf[b as usize]);
                        }
                    }
                }
                gfc.cfg.hf_masking_cap = orig_hfcap;
                if want_nn_feat != 0 && got_nn_feat == 0 {
                    let mut jj_t = 0i32;
                    let nb_t = gi.granule.psymax;
                    f.nb_f[gr as usize][ch as usize] = nb_t;
                    for b_t in 0..nb_t {
                        let nw = gi.granule.width[b_t as usize];
                        let mut eb_t = 0.0f32;
                        let mut pk_t = 0.0f32;
                        let mut ton = 0.0f32;
                        for ii_t in 0..nw {
                            let v = gi.granule.xr[(jj_t + ii_t) as usize];
                            let v2 = v * v;
                            eb_t += v2;
                            if v2 > pk_t {
                                pk_t = v2;
                            }
                        }
                        if eb_t > 1e-20f32 && nw >= 4 {
                            let rn = 0.58f32 + 0.69314718f32 * fq_fast_log2f(nw as f32);
                            let rt = Max(0.7f32 * nw as f32, rn * 1.3f32);
                            ton = fq_fast_log2f(pk_t * nw as f32 / (eb_t * rn))
                                / fq_fast_log2f(rt / rn);
                            ton = Min(Max(ton, 0.0f32), 1.0f32);
                        }
                        f.cur_en_f[gr as usize][ch as usize][b_t as usize] = eb_t;
                        f.tonal_f[gr as usize][ch as usize][b_t as usize] = ton;
                        // C dereferences gfc->ATH unconditionally.
                        if let Some(ath_t) = gfc.ATH.as_deref() {
                            f.ath_f[gr as usize][ch as usize][b_t as usize] =
                                athAdjust(
                                    ath_t.adjust_factor,
                                    ath_t.l[b_t as usize],
                                    ath_t.floor,
                                    gfc.cfg.ATHfixpoint,
                                ) * gfc.sv_qnt.longfact[b_t as usize];
                        }
                        jj_t += nw;
                    }
                }
            }
            gfc.sv_qnt.sfb21_extra = sfb21_extra;
            gfc.l3_side.tt[gr as usize][ch as usize] = gi;
            f.tt[gr as usize][ch as usize] = gi;
        }
    }
    gfc.cfg.hf_masking_cap = orig_hfcap;
}

/// Port of `fq_finalize_frame()` (flame_quant.h:14051-14481),
/// stage 2 of the bidirectional lookahead path: runs on frame
/// N-1 with exact access to frames N and N+1, computes the 14
/// global + 22x16 per-band bidirectional features, evaluates the
/// embedded neural models, applies their per-band corrections to
/// the geometry/masking, then runs `fq_build` +
/// `fq_frame_points`. C's energy pointers (`en_p1` etc., which
/// alias `cur_en` when no future granule matches) are `[f32; 22]`
/// copies plus `en_p1_is_cur` for the one pointer-identity test.
pub fn fq_finalize_frame(
    gfc: &mut LameInternalFlags,
    st: &mut FqState,
    f: &mut FqFrame,
    f_next: Option<&FqFrame>,
    f_next2: Option<&FqFrame>,
) {
    let stereo_t_env = f.stereo_t_env_f;
    let mut l2c = 0.0f64;

    for gr in 0..gfc.cfg.mode_gr {
        let mut mid_dsd_db = [0.0f32; 22];
        let mut mid_dsphi = [0.0f32; 22];
        let mut mid_w3_dw_side = [0.0f32; 22];
        let mut mid_w3_dm_side = [0.0f32; 22];
        let mut mid_w3_dk_side = [0.0f32; 22];
        let mut mid_w3_dfr_side = 0.0f32;
        let mut mid_dsphi_ok = 0i32;
        let mut mid_dsd_nb = 0i32;
        let mut mid_w3_side_ok = 0i32;
        for ch in 0..gfc.cfg.channels_out {
            let gi = f.tt[gr as usize][ch as usize];
            let is_side = (ch == 1 && f.mode_ext == MPG_MD_MS_LR) as i32;
            if f.units[(gr * 2 + ch) as usize].active == 0 {
                if gi.granule.block_type == SHORT_TYPE {
                    st.prev_en_ok[ch as usize] = 0;
                }
                continue;
            }
            {
                let gm_idx = (gi.granule.block_type == SHORT_TYPE) as usize;
                let mut w_save = [0.0f32; SFBMAX];
                let mut did_w_mod = 0i32;
                let mut did_kap_mod = 0i32;
                let nb_t = f.nb_f[gr as usize][ch as usize];

                if st.geom[gm_idx].ready == 0
                    || st.geom[gm_idx].nb != gi.granule.psymax
                    || st.geom[gm_idx].nsf != gi.granule.sfbmax
                {
                    fq_geom_init(gfc, &st.p, &gi, &mut st.geom[gm_idx]);
                }
                let gm = &mut st.geom[gm_idx];
                let long_ok = (gi.granule.block_type != SHORT_TYPE
                    && gm.ready != 0
                    && nb_t > 0
                    && nb_t <= 22) as i32;

                if is_side != 0 {
                    if mid_dsphi_ok != 0 && gi.granule.block_type != SHORT_TYPE {
                        gm.mus_active = 1;
                        gm.mus_dsphi[..22].copy_from_slice(&mid_dsphi[..22]);
                        did_kap_mod = 1;
                    }
                    if mid_w3_side_ok != 0
                        && gi.granule.block_type != SHORT_TYPE
                        && nb_t > 0
                        && nb_t <= 22
                    {
                        if did_w_mod == 0 {
                            w_save = gm.w_band;
                            did_w_mod = 1;
                        }
                        did_kap_mod = 1;
                        for bs_ in 0..nb_t {
                            gm.w_band[bs_ as usize] *=
                                fq_db10(mid_w3_dw_side[bs_ as usize] + mid_w3_dfr_side);
                            f.saved_xmin[gr as usize][ch as usize][bs_ as usize] *=
                                fq_db10(mid_w3_dm_side[bs_ as usize]);
                            gm.kap_mul[bs_ as usize] = fq_db10(mid_w3_dk_side[bs_ as usize]);
                        }
                    }
                    let um_active = f.units[(gr * 2) as usize].active;
                    let um_nb = f.units[(gr * 2) as usize].nb;
                    let um_en = f.units[(gr * 2) as usize].en;
                    let nlow = if gi.granule.block_type != SHORT_TYPE {
                        8
                    } else {
                        12
                    };
                    if um_active != 0 && um_nb == gi.granule.psymax {
                        for b in 0..um_nb {
                            let mut sm =
                                st.side_mask * (if b < nlow { FQ_SIDEMASK_LOW } else { 1.0f32 });
                            if b < mid_dsd_nb {
                                sm *= fq_db10(mid_dsd_db[b as usize]);
                            }
                            let t = sm * um_en[b as usize];
                            if f.saved_xmin[gr as usize][ch as usize][b as usize] < t {
                                f.saved_xmin[gr as usize][ch as usize][b as usize] = t;
                            }
                        }
                    }
                }

                if long_ok != 0 && is_side == 0 {
                    let cur_en = f.cur_en_f[gr as usize][ch as usize];
                    let tonal_b = f.tonal_f[gr as usize][ch as usize];
                    let ath_b = f.ath_f[gr as usize][ch as usize];
                    // Exact future granule t+1 and t+2 band energies
                    let mut en_p1 = cur_en;
                    let mut en_p1_is_cur = true;
                    let en_p2; // C initializes to cur_en, then
                               // reassigns on every path below
                    let mut se_p1: Option<[f32; 22]> = None;
                    let mut stereo_t_next = stereo_t_env;
                    if gr == 0 {
                        if f.nb_f[1][ch as usize] == nb_t {
                            en_p1 = f.cur_en_f[1][ch as usize];
                            en_p1_is_cur = false;
                            if gfc.cfg.channels_out == 2
                                && f.mode_ext == MPG_MD_MS_LR
                                && f.nb_f[1][1] == nb_t
                            {
                                se_p1 = Some(f.cur_en_f[1][1]);
                            }
                        }
                        if let Some(fn_) = f_next {
                            if fn_.nb_f[0][ch as usize] == nb_t {
                                en_p2 = fn_.cur_en_f[0][ch as usize];
                            } else {
                                en_p2 = en_p1;
                            }
                        } else {
                            en_p2 = en_p1;
                        }
                        stereo_t_next = Min(Max((f.r_sm_f[1] - 0.02f32) / 0.12f32, 0.0f32), 1.0f32);
                    } else {
                        if let Some(fn_) = f_next {
                            if fn_.nb_f[0][ch as usize] == nb_t {
                                en_p1 = fn_.cur_en_f[0][ch as usize];
                                en_p1_is_cur = false;
                                if gfc.cfg.channels_out == 2
                                    && fn_.mode_ext == MPG_MD_MS_LR
                                    && fn_.nb_f[0][1] == nb_t
                                {
                                    se_p1 = Some(fn_.cur_en_f[0][1]);
                                }
                                stereo_t_next =
                                    Min(Max((fn_.r_sm_f[0] - 0.02f32) / 0.12f32, 0.0f32), 1.0f32);
                            }
                            if fn_.nb_f[1][ch as usize] == nb_t {
                                en_p2 = fn_.cur_en_f[1][ch as usize];
                            } else {
                                en_p2 = en_p1;
                            }
                        } else {
                            en_p2 = en_p1;
                        }
                    }
                    {
                        let mut g_in = [0.0f32; 14];
                        let mut x_band = [[0.0f32; 16]; 22];
                        let mut le = [0.0f32; 22];
                        let mut le_p1 = [0.0f32; 22];
                        let mut le_p2 = [0.0f32; 22];
                        let mut side_en = [0.0f32; 22];
                        let mut e_tot = 1e-12f32;
                        let (mut e0, mut e1, mut e2, mut e3, mut e4) =
                            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        let mut sum_le = 0.0f32;
                        let mut sum_ton = 0.0f32;
                        let mut sum_fp = 0.0f32;
                        let mut sum_ff = 0.0f32;
                        let mut max_pos_ff = 0.0f32;
                        let mut z_cent = 0.0f32;
                        let has_side_ms = (ch == 0
                            && f.mode_ext == MPG_MD_MS_LR
                            && gfc.cfg.channels_out == 2
                            && f.nb_f[gr as usize][1] == nb_t)
                            as i32;
                        let has_side_lr = (st.p.lr_side_nn != 0
                            && f.mode_ext != MPG_MD_MS_LR
                            && f.virt_side_ok[gr as usize] != 0)
                            as i32;
                        let has_side = (has_side_ms != 0 || has_side_lr != 0) as i32;
                        for b_t in 0..nb_t {
                            let eb = cur_en[b_t as usize];
                            let zb = gm.zb[b_t as usize];
                            side_en[b_t as usize] = if has_side_ms != 0 {
                                f.cur_en_f[gr as usize][1][b_t as usize]
                            } else if has_side_lr != 0 {
                                f.virt_side_f[gr as usize][b_t as usize]
                            } else {
                                0.0f32
                            };
                            le[b_t as usize] = fq_fast_log2f(eb + 1e-12f32);
                            le_p1[b_t as usize] = fq_fast_log2f(en_p1[b_t as usize] + 1e-12f32);
                            le_p2[b_t as usize] = fq_fast_log2f(en_p2[b_t as usize] + 1e-12f32);
                            sum_le += le[b_t as usize];
                            sum_ton += tonal_b[b_t as usize];
                            e_tot += eb;
                            z_cent += eb * zb;
                            if zb < 5.0f32 {
                                e0 += eb;
                            } else if zb < 11.0f32 {
                                e1 += eb;
                            } else if zb < 18.5f32 {
                                e2 += eb;
                            } else if zb < 23.0f32 {
                                e3 += eb;
                            } else {
                                e4 += eb;
                            }
                        }
                        {
                            let mean_le = sum_le / nb_t as f32;
                            let ltot = fq_fast_log2f(e_tot);
                            let mut dw_db = [0.0f32; 22];
                            let mut dm_db = [0.0f32; 22];
                            let mut dk_db = [0.0f32; 22];
                            let mut dfr_db = 0.0f32;
                            let mut dp_lo = 0.0f32;
                            let mut dp_hi = 0.0f32;
                            for b_t in 0..nb_t {
                                let zn = gm.zb[b_t as usize] * (1.0f32 / 24.0f32);
                                let pe = if st.prev_en_ok[ch as usize] != 0 {
                                    st.prev_en[ch as usize][b_t as usize]
                                } else {
                                    cur_en[b_t as usize]
                                };
                                let l_prev = fq_fast_log2f(pe + 1e-12f32);
                                let l_lo = if b_t > 0 {
                                    le[(b_t - 1) as usize]
                                } else {
                                    le[b_t as usize]
                                };
                                let l_hi = if b_t + 1 < nb_t {
                                    le[(b_t + 1) as usize]
                                } else {
                                    le[b_t as usize]
                                };
                                let fp_b = Min(
                                    Max((le[b_t as usize] - l_prev) * (1.0f32 / 6.0f32), -2.0f32),
                                    2.0f32,
                                );
                                let ff_b = Min(
                                    Max(
                                        (le_p1[b_t as usize] - le[b_t as usize])
                                            * (1.0f32 / 6.0f32),
                                        -2.0f32,
                                    ),
                                    2.0f32,
                                );
                                let ff2_b = Min(
                                    Max(
                                        (le_p2[b_t as usize] - le[b_t as usize])
                                            * (1.0f32 / 6.0f32),
                                        -2.0f32,
                                    ),
                                    2.0f32,
                                );
                                let pbi_b = Min(
                                    Max(
                                        (0.5f32 * (l_prev + le_p1[b_t as usize])
                                            - le[b_t as usize])
                                            * (1.0f32 / 6.0f32),
                                        -2.0f32,
                                    ),
                                    2.0f32,
                                );
                                let xb = &mut x_band[b_t as usize];
                                xb[0] = zn;
                                xb[1] = zn * zn;
                                xb[2] = Min(
                                    Max((le[b_t as usize] - mean_le) * (1.0f32 / 12.0f32), -2.0f32),
                                    2.0f32,
                                );
                                xb[3] = Min(
                                    Max((l_lo - le[b_t as usize]) * (1.0f32 / 8.0f32), -2.0f32),
                                    2.0f32,
                                );
                                xb[4] = Min(
                                    Max((l_hi - le[b_t as usize]) * (1.0f32 / 8.0f32), -2.0f32),
                                    2.0f32,
                                );
                                xb[5] = tonal_b[b_t as usize];
                                xb[6] = Min(
                                    Max(
                                        (le[b_t as usize]
                                            - fq_fast_log2f(
                                                f.saved_xmin[gr as usize][ch as usize]
                                                    [b_t as usize]
                                                    + 1e-12f32,
                                            ))
                                            * 0.1f32,
                                        -2.0f32,
                                    ),
                                    2.0f32,
                                );
                                xb[7] = fp_b;
                                xb[8] = Min(
                                    Max(
                                        (le[b_t as usize]
                                            - fq_fast_log2f(ath_b[b_t as usize] + 1e-12f32))
                                            * 0.08f32
                                            - 1.0f32,
                                        -2.0f32,
                                    ),
                                    2.0f32,
                                );
                                xb[9] = if has_side != 0 {
                                    Min(
                                        Max(
                                            (fq_fast_log2f(side_en[b_t as usize] + 1e-12f32)
                                                - le[b_t as usize])
                                                * 0.125f32
                                                + 1.0f32,
                                            -2.0f32,
                                        ),
                                        2.0f32,
                                    )
                                } else {
                                    -2.0f32
                                };
                                xb[10] = if st.prev_coded_ok != 0
                                    && st.prev_coded[ch as usize][b_t as usize] != 0
                                {
                                    1.0f32
                                } else {
                                    -1.0f32
                                };
                                xb[11] = Min(
                                    Max(
                                        (0.5f32 * (l_lo + l_hi) - le[b_t as usize]) * 0.25f32,
                                        -2.0f32,
                                    ),
                                    2.0f32,
                                );
                                xb[12] = ff_b;
                                xb[13] = ff2_b;
                                xb[14] = pbi_b;
                                xb[15] = if let Some(se) = se_p1 {
                                    Min(
                                        Max(
                                            (fq_fast_log2f(se[b_t as usize] + 1e-12f32)
                                                - le_p1[b_t as usize])
                                                * 0.125f32
                                                + 1.0f32,
                                            -2.0f32,
                                        ),
                                        2.0f32,
                                    )
                                } else {
                                    -2.0f32
                                };
                                sum_fp += fp_b.abs();
                                sum_ff += ff_b.abs();
                                if ff_b > max_pos_ff {
                                    max_pos_ff = ff_b;
                                }
                            }
                            g_in[0] = Min(
                                Max((fq_fast_log2f(e0 + 1e-12f32) - ltot) * 0.1f32, -2.0f32),
                                1.0f32,
                            );
                            g_in[1] = Min(
                                Max((fq_fast_log2f(e1 + 1e-12f32) - ltot) * 0.1f32, -2.0f32),
                                1.0f32,
                            );
                            g_in[2] = Min(
                                Max((fq_fast_log2f(e2 + 1e-12f32) - ltot) * 0.1f32, -2.0f32),
                                1.0f32,
                            );
                            g_in[3] = Min(
                                Max((fq_fast_log2f(e3 + 1e-12f32) - ltot) * 0.1f32, -2.0f32),
                                1.0f32,
                            );
                            g_in[4] = Min(
                                Max((fq_fast_log2f(e4 + 1e-12f32) - ltot) * 0.1f32, -2.0f32),
                                1.0f32,
                            );
                            g_in[5] = Min(Max((mean_le - 10.0f32) * 0.1f32, -2.0f32), 2.0f32);
                            g_in[6] = stereo_t_env;
                            g_in[7] = sum_ton / nb_t as f32;
                            g_in[8] = Min(
                                Max(
                                    (gfc.cfg.avg_bitrate as f32 - 64.0f32) * (1.0f32 / 32.0f32),
                                    -1.0f32,
                                ),
                                2.0f32,
                            );
                            g_in[9] = Min(Max(sum_fp / nb_t as f32, 0.0f32), 2.0f32);
                            g_in[10] = Min(Max(sum_ff / nb_t as f32, 0.0f32), 2.0f32);
                            g_in[11] = max_pos_ff;
                            g_in[12] = stereo_t_next;
                            g_in[13] =
                                Min(Max((z_cent / e_tot) * (1.0f32 / 24.0f32), 0.0f32), 1.0f32);

                            {
                                let mut mo = FqMusOut::default();
                                let mut uo = FqUnivOut::default();
                                let mut w3o = FqW3Out::default();
                                let mut u_ctx = [0.0f32; 8];
                                let mut w3_ctx = [0.0f32; 12];
                                let mut x_w3 = [[0.0f32; 4]; 22];
                                let mut e_pres = 0.0f32;
                                let mut e_sib = 0.0f32;
                                let mut max_fut_ltot = ltot;
                                let mut n_above_ath = 0i32;
                                let is_lr_f = (gfc.cfg.channels_out == 2
                                    && f.mode_ext != MPG_MD_MS_LR)
                                    as i32;
                                let w3_sc = if st.p.w3_scale < 0.0f32 {
                                    0.0f32
                                } else if st.p.w3_scale > 0.0f32 {
                                    st.p.w3_scale
                                } else {
                                    1.0f32
                                };
                                for b_t in 0..nb_t {
                                    let zb = gm.zb[b_t as usize];
                                    if zb >= 13.0f32 && zb < 20.0f32 {
                                        e_pres += cur_en[b_t as usize];
                                    } else if zb >= 20.0f32 && zb < 22.8f32 {
                                        e_sib += cur_en[b_t as usize];
                                    }
                                    if cur_en[b_t as usize] > ath_b[b_t as usize] * 2.0f32 {
                                        n_above_ath += 1;
                                    }
                                }
                                if let Some(fn_) = f_next {
                                    if fn_.nb_f[0][ch as usize] == nb_t {
                                        for fg in 0..gfc.cfg.mode_gr {
                                            let mut ef = 1e-12f32;
                                            for b_t in 0..nb_t {
                                                ef += fn_.cur_en_f[fg as usize][ch as usize]
                                                    [b_t as usize];
                                            }
                                            let lf = fq_fast_log2f(ef);
                                            if lf > max_fut_ltot {
                                                max_fut_ltot = lf;
                                            }
                                        }
                                    }
                                }
                                if let Some(fn2) = f_next2 {
                                    if fn2.nb_f[0][ch as usize] == nb_t {
                                        for fg in 0..gfc.cfg.mode_gr {
                                            let mut ef = 1e-12f32;
                                            for b_t in 0..nb_t {
                                                ef += fn2.cur_en_f[fg as usize][ch as usize]
                                                    [b_t as usize];
                                            }
                                            let lf = fq_fast_log2f(ef);
                                            if lf > max_fut_ltot {
                                                max_fut_ltot = lf;
                                            }
                                        }
                                    }
                                }
                                if st.ema_le_ok == 0 {
                                    st.ema_le = mean_le;
                                    st.ema_le_ok = 1;
                                } else if e_tot > 1e-6f32 {
                                    st.ema_le = 0.96f32 * st.ema_le + 0.04f32 * mean_le;
                                }
                                if st.ema_le_fast_ok == 0 {
                                    st.ema_le_fast = mean_le;
                                    st.ema_le_fast_ok = 1;
                                } else if e_tot > 1e-6f32 {
                                    st.ema_le_fast = 0.82f32 * st.ema_le_fast + 0.18f32 * mean_le;
                                }
                                u_ctx[0] = Min(
                                    Max(
                                        (f.mean_bits as f32 / (1.0f32 + stereo_t_env) - 1671.0f32)
                                            * (1.0f32 / 600.0f32),
                                        -2.0f32,
                                    ),
                                    2.5f32,
                                );
                                u_ctx[1] = (gfc.cfg.samplerate_out as f32 - 44100.0f32)
                                    * (1.0f32 / 3900.0f32);
                                u_ctx[2] = if gfc.cfg.channels_out == 1 {
                                    1.0f32
                                } else {
                                    0.0f32
                                };
                                u_ctx[3] =
                                    Min(Max((mean_le - st.ema_le) * 0.125f32, -2.0f32), 2.0f32);
                                u_ctx[4] = Min(
                                    Max(
                                        (fq_fast_log2f(e_pres + 1e-12f32) - ltot) * 0.1f32,
                                        -2.0f32,
                                    ),
                                    1.0f32,
                                );
                                u_ctx[5] = Min(
                                    Max((fq_fast_log2f(e_sib + 1e-12f32) - ltot) * 0.1f32, -2.0f32),
                                    1.0f32,
                                );
                                u_ctx[6] =
                                    Min(Max((max_fut_ltot - ltot) * 0.125f32, -1.0f32), 2.0f32);
                                u_ctx[7] = stereo_t_env;
                                w3_ctx[..8].copy_from_slice(&u_ctx);
                                w3_ctx[8] = if is_lr_f != 0 { 1.0f32 } else { 0.0f32 };
                                w3_ctx[9] = if gfc.cfg.channels_out == 2 {
                                    Min(
                                        Max((f.r_sm_f[gr as usize] - 0.02f32) * 4.0f32, 0.0f32),
                                        2.0f32,
                                    )
                                } else {
                                    0.0f32
                                };
                                w3_ctx[10] =
                                    Min(Max((mean_le - st.ema_le_fast) * 0.25f32, -2.0f32), 2.0f32);
                                w3_ctx[11] = (n_above_ath as f32 / nb_t as f32) * 2.0f32 - 1.0f32;
                                {
                                    let has_other_lr = (is_lr_f != 0
                                        && f.nb_f[gr as usize][(1 - ch) as usize] == nb_t)
                                        as i32;
                                    let other_en = if has_other_lr != 0 {
                                        Some(f.cur_en_f[gr as usize][(1 - ch) as usize])
                                    } else {
                                        None
                                    };
                                    for b_t in 0..nb_t {
                                        let zb = gm.zb[b_t as usize];
                                        x_w3[b_t as usize][0] = if let Some(oe) = other_en {
                                            Min(
                                                Max(
                                                    (le[b_t as usize]
                                                        - fq_fast_log2f(
                                                            oe[b_t as usize] + 1e-12f32,
                                                        ))
                                                        * 0.125f32,
                                                    -2.0f32,
                                                ),
                                                2.0f32,
                                            )
                                        } else if has_side != 0 {
                                            Min(
                                                Max(
                                                    (fq_fast_log2f(
                                                        side_en[b_t as usize] + 1e-12f32,
                                                    ) - le[b_t as usize])
                                                        * 0.125f32
                                                        + 1.0f32,
                                                    -2.0f32,
                                                ),
                                                2.0f32,
                                            )
                                        } else {
                                            0.0f32
                                        };
                                        x_w3[b_t as usize][1] = Min(
                                            Max(
                                                (le[b_t as usize] - ltot) * 0.125f32 + 1.0f32,
                                                -2.0f32,
                                            ),
                                            2.0f32,
                                        );
                                        x_w3[b_t as usize][2] =
                                            Min(Max((zb - 20.0f32) * 0.25f32, 0.0f32), 1.0f32)
                                                * Min(
                                                    Max(1.0f32 - tonal_b[b_t as usize], 0.0f32),
                                                    1.0f32,
                                                );
                                        x_w3[b_t as usize][3] = Min(
                                            Max(
                                                1.0f32
                                                    - 0.5f32
                                                        * (le_p1[b_t as usize] - le[b_t as usize])
                                                            .abs(),
                                                -1.0f32,
                                            ),
                                            1.0f32,
                                        );
                                    }
                                }
                                let zb22: [f32; 22] = std::array::from_fn(|i| gm.zb[i]);
                                fq_nn_eval(
                                    &g_in,
                                    &x_band,
                                    nb_t,
                                    stereo_t_env,
                                    st.p.nn_scale,
                                    st.p.mus_nn_scale,
                                    Some(&u_ctx),
                                    Some(&zb22),
                                    Some(&w3_ctx),
                                    Some(&x_w3),
                                    w3_sc,
                                    &mut dw_db,
                                    &mut dm_db,
                                    &mut dk_db,
                                    &mut dfr_db,
                                    Some(&mut mid_dsd_db),
                                    Some(&mut dp_lo),
                                    Some(&mut dp_hi),
                                    Some(&mut mo),
                                    Some(&mut uo),
                                    Some(&mut w3o),
                                );
                                {
                                    let mm = if w3o.active != 0 {
                                        w3o.dmus_mul
                                    } else {
                                        1.0f32
                                    };
                                    mid_dsd_nb = nb_t;
                                    w_save = gm.w_band;
                                    did_w_mod = 1;
                                    did_kap_mod = 1;
                                    {
                                        let dmb_tot =
                                            (if st.p.mus_nn_scale > 0.0f32
                                                && stereo_t_env > 0.001f32
                                            {
                                                mm * mo.dmb
                                            } else {
                                                0.0f32
                                            }) + (if uo.active != 0 { uo.dmb } else { 0.0f32 })
                                                + (if w3o.active != 0 { w3o.dmb } else { 0.0f32 });
                                        if dmb_tot > 0.01f32 {
                                            let mut xm_m = f.saved_xmin[gr as usize][ch as usize];
                                            let mut fp_tmp = st.p;
                                            fp_tmp.mask_blend = Min(dmb_tot, 0.65f32);
                                            fq_mask_model(gfc, &fp_tmp, gm, &gi, &mut xm_m);
                                            f.saved_xmin[gr as usize][ch as usize] = xm_m;
                                        }
                                    }
                                    gm.mus_active = (st.p.mus_nn_scale > 0.0f32
                                        && stereo_t_env > 0.001f32
                                        && mm > 0.01f32)
                                        as i32;
                                    gm.u_active = (uo.active != 0 || w3o.active != 0) as i32;
                                    {
                                        let at_base = if gm.mus_active != 0 {
                                            fq_nn_mus_w[1021]
                                        } else if uo.active != 0 {
                                            uo.air_target
                                        } else {
                                            fq_nn_mus_w[1021]
                                        };
                                        let ah_base = if gm.mus_active != 0 {
                                            fq_nn_mus_w[1022]
                                        } else if uo.active != 0 {
                                            uo.air_thr
                                        } else {
                                            fq_nn_mus_w[1022]
                                        };
                                        gm.air_target_g = if w3o.active != 0 {
                                            Min(Max(at_base + w3o.dair_target, 0.45f32), 0.96f32)
                                        } else {
                                            at_base
                                        };
                                        gm.air_thr_g = if w3o.active != 0 {
                                            Min(Max(ah_base + w3o.dair_thr, 0.10f32), 0.44f32)
                                        } else {
                                            ah_base
                                        };
                                    }
                                    {
                                        let hc_db = (if gm.mus_active != 0 {
                                            mm * mo.dhcap_db
                                        } else {
                                            0.0f32
                                        }) + (if uo.active != 0 {
                                            uo.dhcap_db
                                        } else {
                                            0.0f32
                                        }) + (if w3o.active != 0 {
                                            w3o.dhcap_db
                                        } else {
                                            0.0f32
                                        });
                                        gm.mus_hcap_mul = if gm.mus_active != 0
                                            || uo.active != 0
                                            || w3o.active != 0
                                        {
                                            fq_db10(hc_db)
                                        } else {
                                            1.0f32
                                        };
                                    }
                                    mid_dsphi_ok = (gm.mus_active != 0
                                        || (uo.active != 0 && stereo_t_env > 0.001f32))
                                        as i32;
                                    if w3o.active != 0
                                        && stereo_t_env > 0.001f32
                                        && is_lr_f == 0
                                        && ch == 0
                                    {
                                        mid_w3_side_ok = 1;
                                        mid_w3_dfr_side = w3o.dfr_side;
                                        for b_t in 0..nb_t {
                                            mid_w3_dw_side[b_t as usize] =
                                                w3o.dw_side[b_t as usize];
                                            mid_w3_dm_side[b_t as usize] =
                                                w3o.dm_side[b_t as usize];
                                            mid_w3_dk_side[b_t as usize] =
                                                w3o.dk_side[b_t as usize];
                                        }
                                    }
                                    for b_t in 0..nb_t {
                                        let mut dk_u = dk_db[b_t as usize]
                                            + mm * mo.dk[b_t as usize]
                                            + uo.dk[b_t as usize]
                                            + w3o.dk[b_t as usize];
                                        let mut dm_u = dm_db[b_t as usize]
                                            + mm * mo.dm[b_t as usize]
                                            + uo.dm[b_t as usize]
                                            + w3o.dm[b_t as usize];
                                        if gm.zb[b_t as usize] > 21.0f32 {
                                            let t_hf = Min(
                                                Max(
                                                    (gm.zb[b_t as usize] - 21.0f32)
                                                        * (1.0f32 / 3.0f32),
                                                    0.0f32,
                                                ),
                                                1.0f32,
                                            );
                                            if uo.active != 0 && uo.hfr_sub != 0.0f32 {
                                                dm_u -= uo.hfr_sub * t_hf;
                                            }
                                            if w3o.active != 0
                                                && (w3o.hfr_sub != 0.0f32 || w3o.lr_hfr != 0.0f32)
                                            {
                                                dm_u -= (w3o.hfr_sub + w3o.lr_hfr) * t_hf;
                                            }
                                        }
                                        if (gm.mus_active != 0 || uo.active != 0 || w3o.active != 0)
                                            && b_t >= 15
                                            && st.prev_en_ok[ch as usize] != 0
                                            && !en_p1_is_cur
                                        {
                                            let hc_w = (if gm.mus_active != 0 {
                                                mm * fq_nn_mus_w[1023]
                                                    * stereo_t_env
                                                    * st.p.mus_nn_scale
                                            } else {
                                                0.0f32
                                            }) + (if uo.active != 0 {
                                                uo.hf_cont
                                            } else {
                                                0.0f32
                                            }) + (if w3o.active != 0 {
                                                w3o.hf_cont
                                            } else {
                                                0.0f32
                                            });
                                            if hc_w > 0.001f32 {
                                                let ec = cur_en[b_t as usize];
                                                let ep = st.prev_en[ch as usize][b_t as usize];
                                                let en1 = en_p1[b_t as usize];
                                                if ec > ath_b[b_t as usize] * 2.0f32
                                                    && ep > 1e-12f32
                                                    && en1 > 1e-12f32
                                                {
                                                    let dp = fq_fast_log2f(
                                                        (ec + 1e-12f32) / (ep + 1e-12f32),
                                                    )
                                                    .abs();
                                                    let dn = fq_fast_log2f(
                                                        (ec + 1e-12f32) / (en1 + 1e-12f32),
                                                    )
                                                    .abs();
                                                    if dp < 2.0f32 && dn < 2.0f32 {
                                                        dk_u +=
                                                            hc_w * (1.0f32 - 0.25f32 * (dp + dn));
                                                    }
                                                }
                                            }
                                        }
                                        gm.w_band[b_t as usize] *= fq_db10(
                                            dw_db[b_t as usize]
                                                + dfr_db
                                                + mm * (mo.dw[b_t as usize] + mo.dfr)
                                                + uo.dw[b_t as usize]
                                                + uo.dfr
                                                + w3o.dw[b_t as usize]
                                                + w3o.dfr_resv,
                                        );
                                        f.saved_xmin[gr as usize][ch as usize][b_t as usize] *=
                                            fq_db10(dm_u);
                                        gm.kap_mul[b_t as usize] = fq_db10(dk_u);
                                        gm.mus_dplo[b_t as usize] = mm * mo.dplo[b_t as usize]
                                            + uo.dplo[b_t as usize]
                                            + w3o.dplo[b_t as usize];
                                        gm.mus_dphi[b_t as usize] = mm * mo.dphi[b_t as usize]
                                            + uo.dphi[b_t as usize]
                                            + w3o.dphi[b_t as usize];
                                        {
                                            let mut env_v = mm * mo.env[b_t as usize]
                                                + uo.env[b_t as usize]
                                                + w3o.denv[b_t as usize];
                                            if w3o.active != 0
                                                && w3o.lr_air != 0.0f32
                                                && b_t >= 14
                                                && gm.zb[b_t as usize] >= 20.0f32
                                            {
                                                env_v += w3o.lr_air
                                                    * Min(
                                                        Max(1.0f32 - tonal_b[b_t as usize], 0.0f32),
                                                        1.0f32,
                                                    );
                                            }
                                            gm.mus_env[b_t as usize] =
                                                Min(Max(env_v, 0.0f32), 0.85f32);
                                        }
                                        mid_dsd_db[b_t as usize] += mm * mo.dsd[b_t as usize]
                                            + uo.dsd[b_t as usize]
                                            + w3o.dsd[b_t as usize];
                                        mid_dsphi[b_t as usize] =
                                            mm * mo.dsphi[b_t as usize] + uo.dsphi[b_t as usize];
                                    }
                                    gm.dp_lo = dp_lo;
                                    gm.dp_hi = dp_hi;
                                }
                            }
                        }
                    }
                }

                if long_ok != 0
                    && st.p.hyst != 0.0f32
                    && st.prev_coded_ok != 0
                    && st.prev_en_ok[ch as usize] != 0
                {
                    did_kap_mod = 1;
                    let mut b_t = 0;
                    while b_t < nb_t && b_t < 22 {
                        if gm.zb[b_t as usize] > 14.0f32
                            && f.cur_en_f[gr as usize][ch as usize][b_t as usize]
                                > f.saved_xmin[gr as usize][ch as usize][b_t as usize]
                        {
                            let pe = st.prev_en[ch as usize][b_t as usize];
                            let d_en = fq_fast_log2f(
                                (f.cur_en_f[gr as usize][ch as usize][b_t as usize] + 1e-12f32)
                                    / (pe + 1e-12f32),
                            )
                            .abs();
                            if d_en < 1.5f32 {
                                if st.prev_coded[ch as usize][b_t as usize] != 0 {
                                    gm.kap_mul[b_t as usize] *= 1.0f32 + st.p.hyst;
                                } else {
                                    gm.kap_mul[b_t as usize] *=
                                        1.0f32 / (1.0f32 + 0.5f32 * st.p.hyst);
                                }
                            }
                        }
                        b_t += 1;
                    }
                }
                if long_ok != 0 {
                    st.prev_en[ch as usize][..nb_t as usize]
                        .copy_from_slice(&f.cur_en_f[gr as usize][ch as usize][..nb_t as usize]);
                    st.prev_en_ok[ch as usize] = 1;
                } else if gi.granule.block_type == SHORT_TYPE {
                    st.prev_en_ok[ch as usize] = 0;
                    if is_side == 0
                        && fq_w3_w_loaded == 2
                        && st.p.w3_scale >= 0.0f32
                        && gm.ready != 0
                        && nb_t > 0
                    {
                        let w3_sc_s = if st.p.w3_scale > 0.0f32 {
                            st.p.w3_scale
                        } else {
                            1.0f32
                        };
                        let hp_sh_sal = 4.0f32 * fq_tanhf(fq_w3_w[1848]) * w3_sc_s;
                        let hp_sh_flux = 4.0f32 * fq_tanhf(fq_w3_w[1849]) * w3_sc_s;
                        if hp_sh_sal.abs() > 1e-4f32 || hp_sh_flux.abs() > 1e-4f32 {
                            let mut sum_ls = 0.0f32;
                            for bs in 0..nb_t {
                                sum_ls += fq_fast_log2f(
                                    f.cur_en_f[gr as usize][ch as usize][bs as usize] + 1e-12f32,
                                );
                            }
                            let ml_s = sum_ls / nb_t as f32;
                            let surge_s = if st.ema_le_fast_ok != 0 {
                                Min(Max((ml_s - st.ema_le_fast) * 0.25f32, -2.0f32), 2.0f32)
                            } else {
                                0.0f32
                            };
                            let dfr_sh =
                                Min(Max(hp_sh_sal + hp_sh_flux * surge_s, -5.0f32), 5.0f32);
                            if dfr_sh.abs() > 1e-4f32 {
                                let mul_s = 10.0f32.powf(0.1f32 * dfr_sh);
                                if did_w_mod == 0 {
                                    w_save = gm.w_band;
                                    did_w_mod = 1;
                                }
                                for bs in 0..gm.nb {
                                    gm.w_band[bs as usize] *= mul_s;
                                }
                            }
                        }
                    }
                }

                f.units[(gr * 2 + ch) as usize].frame_seed_u =
                    f.frame_seed_f.wrapping_add((gr * 2 + ch) as u32 * 37u32);
                fq_build(
                    gfc,
                    &st.p,
                    Some(&*gm),
                    &gi,
                    &f.saved_xmin[gr as usize][ch as usize],
                    &f.xrpow[gr as usize][ch as usize],
                    &mut f.units[(gr * 2 + ch) as usize],
                    2.0f64.powf(f.l2_floor) as f32,
                    0,
                    is_side,
                    stereo_t_env,
                );
                if did_kap_mod != 0 {
                    for b_t in 0..22 {
                        gm.kap_mul[b_t] = 1.0f32;
                        gm.mus_dplo[b_t] = 0.0f32;
                        gm.mus_dphi[b_t] = 0.0f32;
                        gm.mus_dsphi[b_t] = 0.0f32;
                        gm.mus_env[b_t] = 0.0f32;
                    }
                    gm.dp_lo = 0.0f32;
                    gm.dp_hi = 0.0f32;
                    gm.mus_active = 0;
                    gm.u_active = 0;
                    gm.mus_hcap_mul = 1.0f32;
                    gm.air_target_g = 0.0f32;
                    gm.air_thr_g = 0.0f32;
                }
                if did_w_mod != 0 {
                    gm.w_band = w_save;
                }
            }
        }
    }
    let maxbits = f.mean_bits + f.resv_max_f;
    fq_frame_points(
        gfc,
        &st.p,
        &mut st.sc,
        f,
        st.l2_center,
        maxbits,
        st.proxy_b_ratio,
        st.proxy_D_ratio,
        &mut l2c,
    );
    st.l2_center = l2c;
    f.built = 1;
}

/// Take a ring frame out for analysis/solve, swapping the spare
/// into its slot. C keeps `fq_frame *` pointers into the ring;
/// boxing makes the take/put-back O(1) instead of a ~550 KB move.
fn take_frame(st: &mut FqState, idx: usize) -> Box<FqFrame> {
    let spare = st.spare.take().unwrap_or_default();
    std::mem::replace(&mut st.q[idx], spare)
}

/// Put a taken frame back into its ring slot; the spare that was
/// holding the slot becomes the new spare.
fn put_frame(st: &mut FqState, idx: usize, f: Box<FqFrame>) {
    st.spare = Some(std::mem::replace(&mut st.q[idx], f));
}

/// Port of `flame_cbr_frame()` (flame_quant.h:14483-14774): the
/// entry point quantize.c calls once per frame. Lazily creates
/// the lookahead state, analyses the new frame into the queue
/// (with RDO M/S-vs-L/R trial selection and the neural
/// prepare/finalize pipeline when enabled), and once the queue
/// is full writes the oldest frame: reservoir plan, frame solve
/// (with the mpg123 headroom retry), scfsi marking and reservoir
/// accounting. While the queue fills, `flame_skip_output` tells
/// the caller to emit nothing. C's calloc-failure path
/// (`internal_error = 1`) has no analogue: Rust allocation
/// failure aborts.
pub fn flame_cbr_frame(gfc: &mut LameInternalFlags, ratio: &[[IiiPsyRatio; 2]; 2]) {
    if gfc.flame.is_none() {
        // C: fq_tables_init() — the OnceLock tables build on
        // first fq_tables() use; warm them here as C does.
        let _ = super::fq_tables();
        let mut st = Box::new(FqState::default());
        st.p = gfc.cfg.flame;
        st.side_mask = if st.p.side_mask == -30.0f32 {
            0.001f32
        } else {
            10.0f64.powf(0.1 * st.p.side_mask as f64) as f32
        };
        st.cap = Max(st.p.lookahead, 0) + 1;
        st.q = (0..st.cap).map(|_| Box::<FqFrame>::default()).collect();
        st.stereo_env = -1.0f32;
        st.rdoq_b_ratio = 0.96f32;
        st.est_b_ratio = 1.00f32;
        st.rdoq_D_ratio = 0.98f32;
        st.proxy_b_ratio = 1.05f32;
        st.proxy_D_ratio = 1.00f32;
        gfc.flame = Some(st);
    }
    // Taken out so helpers can take `&mut LameInternalFlags` and
    // `&mut FqState` at once; put back on every exit path.
    let mut st = match gfc.flame.take() {
        Some(st) => st,
        None => return,
    };
    let mut mean_bits = 0i32;
    let mut l2c = 0.0f64;
    let mut l2_used = 0.0f64;
    let mut d_used = 0.0f32; // C D_used

    // analyse the new frame into the queue
    let new_idx = ((st.head + st.count) % st.cap) as usize;
    let mut f = take_frame(&mut st, new_idx);
    f.mode_ext = gfc.ov_enc.mode_ext;
    f.padding = gfc.ov_enc.padding;
    f.hyst_done = 0;
    f.mean_bits = getframebits(gfc) - gfc.cfg.sideinfo_len * 8;
    f.frame_seed_f = ((st.nout + st.count as i64) as u32)
        .wrapping_mul(1664525u32)
        .wrapping_add(1013904223u32);
    let mut resv_max = Min(
        gfc.cfg.buffer_constraint - getframebits(gfc),
        (8 * 256) * gfc.cfg.mode_gr - 8,
    );
    if resv_max < 0 || gfc.cfg.disable_reservoir != 0 {
        resv_max = 0;
    }
    f.l2_floor = st.l2_center - super::FQ_DEPTH;
    {
        let r_fr = if !gfc.flame_ms_ener_ratio.is_empty() && gfc.cfg.channels_out == 2 {
            0.5f32 * (gfc.flame_ms_ener_ratio[0] + gfc.flame_ms_ener_ratio[1])
        } else {
            0.0f32
        };
        st.stereo_env = if st.stereo_env < 0.0f32 {
            r_fr
        } else {
            0.96f32 * st.stereo_env + 0.04f32 * r_fr
        };
    }

    // Keep near-mono frames in M/S when both channels share block
    // types, preventing spurious L/R switches on mono speech.
    {
        let force_nm_ms = gfc.cfg.mode == MpegMode::JOINT_STEREO
            && gfc.cfg.force_ms == 0
            && gfc.cfg.channels_out == 2
            && gfc.ov_enc.mode_ext != MPG_MD_MS_LR
            && gfc.flame_masking_ms.is_some()
            && gfc.flame_ms_ener_ratio.len() >= 2
            && gfc.flame_ms_ener_ratio[0] < 0.05f32
            && gfc.flame_ms_ener_ratio[1] < 0.05f32
            && gfc.l3_side.tt[0][0].granule.block_type == gfc.l3_side.tt[0][1].granule.block_type
            && gfc.l3_side.tt[1][0].granule.block_type == gfc.l3_side.tt[1][1].granule.block_type;
        // C points use_ratio at flame_masking_ms or the caller's
        // ratio; the arrays are Copy, so the choice is a copy.
        let mut use_ratio = *ratio;
        if force_nm_ms {
            if let Some(ms) = gfc.flame_masking_ms.as_deref() {
                use_ratio = *ms;
            }
        }
        let mut use_mext = if force_nm_ms {
            MPG_MD_MS_LR
        } else {
            gfc.ov_enc.mode_ext
        };

        // True RDO MS vs LR frame selection when enabled
        if st.p.rdo_ms > 0
            && !force_nm_ms
            && gfc.cfg.mode == MpegMode::JOINT_STEREO
            && gfc.cfg.force_ms == 0
            && gfc.cfg.channels_out == 2
            && gfc.flame_masking_ms.is_some()
            && gfc.flame_masking_lr.is_some()
            && gfc.l3_side.tt[0][0].granule.block_type == gfc.l3_side.tt[0][1].granule.block_type
            && gfc.l3_side.tt[1][0].granule.block_type == gfc.l3_side.tt[1][1].granule.block_type
            && (gfc.flame_ms_ener_ratio.len() < 2
                || gfc.flame_ms_ener_ratio[0] >= 0.04f32
                || gfc.flame_ms_ener_ratio[1] >= 0.04f32)
        {
            let mut ft = match st.rdo_trial.take() {
                Some(ft) => ft,
                None => Box::new(FqFrame::default()),
            };
            {
                let ratio_ms = match gfc.flame_masking_ms.as_deref() {
                    Some(ms) => *ms,
                    None => *ratio,
                };
                let ratio_lr = match gfc.flame_masking_lr.as_deref() {
                    Some(lr) => *lr,
                    None => *ratio,
                };
                let saved_tt = gfc.l3_side.tt;
                let saved_prev_en = st.prev_en;
                let saved_prev_en_ok = st.prev_en_ok;
                let lam_t = 2.0f64.powf(st.l2_center) as f32;
                let mut b_ms = [0.0f32; 1];
                let mut d_ms = [0.0f32; 1]; // C D_ms
                let mut b_lr = [0.0f32; 1];
                let mut d_lr = [0.0f32; 1]; // C D_lr
                let mbias = if st.p.ms_bias > 0.0f32 {
                    st.p.ms_bias
                } else {
                    1.0f32
                };
                // Trial 1: MS
                ft.l2_floor = f.l2_floor;
                ft.frame_seed_f = f.frame_seed_f;
                fq_analyze_units(gfc, &mut st, &mut ft, &ratio_ms, MPG_MD_MS_LR);
                fq_proxy_frame_batch(gfc, &st.p, &ft, &[lam_t], 1, &mut b_ms, &mut d_ms);
                // Restore raw L/R and prev_en, Trial 2: LR
                gfc.l3_side.tt = saved_tt;
                st.prev_en = saved_prev_en;
                st.prev_en_ok = saved_prev_en_ok;
                ft.l2_floor = f.l2_floor;
                ft.frame_seed_f = f.frame_seed_f;
                fq_analyze_units(gfc, &mut st, &mut ft, &ratio_lr, MPG_MD_LR_LR);
                fq_proxy_frame_batch(gfc, &st.p, &ft, &[lam_t], 1, &mut b_lr, &mut d_lr);
                // Restore raw L/R and prev_en for final encode
                gfc.l3_side.tt = saved_tt;
                st.prev_en = saved_prev_en;
                st.prev_en_ok = saved_prev_en_ok;
                {
                    let j_ms = d_ms[0] + lam_t * b_ms[0] * st.proxy_b_ratio; // C J_ms
                    let j_lr = d_lr[0] + lam_t * b_lr[0] * st.proxy_b_ratio; // C J_lr
                    if j_lr * mbias < j_ms {
                        use_mext = MPG_MD_LR_LR;
                        use_ratio = ratio_lr;
                    } else {
                        use_mext = MPG_MD_MS_LR;
                        use_ratio = ratio_ms;
                    }
                }
            }
            st.rdo_trial = Some(ft);
        }

        if st.p.nn_scale > 0.0f32 {
            fq_prepare_frame(gfc, &mut st, &mut f, &use_ratio, use_mext, resv_max);
            if st.cap >= 3 {
                if st.count >= 2 {
                    let p2_idx = ((st.head + st.count - 2) % st.cap) as usize;
                    let p1_idx = ((st.head + st.count - 1) % st.cap) as usize;
                    if st.q[p2_idx].built == 0 {
                        let mut fp2 = take_frame(&mut st, p2_idx);
                        let fp1 = take_frame(&mut st, p1_idx);
                        fq_finalize_frame(gfc, &mut st, &mut fp2, Some(&fp1), Some(&f));
                        put_frame(&mut st, p1_idx, fp1);
                        put_frame(&mut st, p2_idx, fp2);
                    }
                }
            } else {
                let prev_idx = if st.count > 0 {
                    (st.head + st.count - 1) % st.cap
                } else {
                    -1
                };
                if prev_idx >= 0 && st.q[prev_idx as usize].built == 0 {
                    let mut fprev = take_frame(&mut st, prev_idx as usize);
                    fq_finalize_frame(gfc, &mut st, &mut fprev, Some(&f), None);
                    put_frame(&mut st, prev_idx as usize, fprev);
                }
                if st.cap <= 1 {
                    fq_finalize_frame(gfc, &mut st, &mut f, None, None);
                }
            }
            put_frame(&mut st, new_idx, f);
            st.count += 1;
        } else {
            fq_analyze_units(gfc, &mut st, &mut f, &use_ratio, use_mext);
            let maxbits = f.mean_bits + resv_max;
            fq_frame_points(
                gfc,
                &st.p,
                &mut st.sc,
                &mut f,
                st.l2_center,
                maxbits,
                st.proxy_b_ratio,
                st.proxy_D_ratio,
                &mut l2c,
            );
            st.l2_center = l2c;
            f.built = 1;
            put_frame(&mut st, new_idx, f);
            st.count += 1;
        }
    }

    if st.count < st.cap {
        gfc.flame_skip_output = 1;
        gfc.flame = Some(st);
        return;
    }

    // write the oldest frame
    let head_idx = st.head as usize;
    let mut f = take_frame(&mut st, head_idx);
    if f.built == 0 {
        let n1_idx = ((st.head + 1) % st.cap) as usize;
        let n2_idx = ((st.head + 2) % st.cap) as usize;
        let fn1 = if st.count >= 2 {
            Some(take_frame(&mut st, n1_idx))
        } else {
            None
        };
        let fn2 = if st.count >= 3 {
            Some(take_frame(&mut st, n2_idx))
        } else {
            None
        };
        fq_finalize_frame(gfc, &mut st, &mut f, fn1.as_deref(), fn2.as_deref());
        if let Some(fn1) = fn1 {
            put_frame(&mut st, n1_idx, fn1);
        }
        if let Some(fn2) = fn2 {
            put_frame(&mut st, n2_idx, fn2);
        }
    }
    if f.hyst_done == 0 {
        // Anti-birdie hysteresis: the hole penalty of a steady
        // high band is raised where the granule before this frame
        // coded the band and lowered where it did not. That is
        // only known now that the frame before has been written,
        // so the tables are scaled here and not when the frame
        // was analysed, lookahead frames earlier.
        f.hyst_done = 1;
        if st.prev_coded_ok != 0 {
            for gr in 0..gfc.cfg.mode_gr {
                for ch in 0..gfc.cfg.channels_out {
                    let u_idx = (gr * 2 + ch) as usize;
                    if f.units[u_idx].active == 0
                        || f.units[u_idx].is_short != 0
                        || f.units[u_idx].hyst_mask == 0
                    {
                        continue;
                    }
                    let mut b = 0;
                    while b < f.units[u_idx].nb && b < 22 {
                        let m = if st.prev_coded[ch as usize][b as usize] != 0 {
                            1.0f32 + st.p.hyst
                        } else {
                            1.0f32 / (1.0f32 + 0.5f32 * st.p.hyst)
                        };
                        if ((f.units[u_idx].hyst_mask >> b) & 1) != 0
                            && f.units[u_idx].pz[b as usize] > 0.0f32
                        {
                            f.units[u_idx].kn[b as usize] *= m;
                            f.units[u_idx].pz[b as usize] *= m;
                            for v in 0..FQ_NV {
                                for k in 0..FQ_NS {
                                    f.units[u_idx].fbp[v][b as usize][k] = f.units[u_idx].fb[v]
                                        [b as usize][k]
                                        + m * (f.units[u_idx].fbp[v][b as usize][k]
                                            - f.units[u_idx].fb[v][b as usize][k]);
                                }
                            }
                        }
                        b += 1;
                    }
                }
            }
        }
    }
    gfc.ov_enc.mode_ext = f.mode_ext;
    gfc.ov_enc.padding = f.padding;
    let _ = ResvFrameBegin(gfc, &mut mean_bits);
    // fq_plan reads the head frame from the queue (C: f points
    // into st->q); put the taken frame back for the plan, then
    // take it out again for the solve.
    put_frame(&mut st, head_idx, f);
    let budget = fq_plan(&mut st, gfc.sv_enc.ResvSize, gfc.sv_enc.ResvMax);
    f = take_frame(&mut st, head_idx);
    let mut bits;
    {
        let previous_est = st.est_b_ratio;
        let previous_rdoq = st.rdoq_D_ratio;
        let available = f.mean_bits + 8 * st.r0;
        bits = fq_frame_solve(
            gfc,
            &st.p,
            &mut st.sc,
            &mut f,
            budget,
            &st.V[st.Vfut],
            st.r0,
            st.rcap0,
            &mut st.est_b_ratio,
            &mut st.rdoq_D_ratio,
            &mut l2_used,
            &mut d_used,
        );
        // mpg123 reads ahead while decoding Huffman codes. If a
        // tiny final granule begins in the last few bytes of the
        // physical frame, some decoders discard PCM even though
        // the declared codes fit.
        if gfc.cfg.vbr == VbrMode::vbr_off && available - bits < 32 {
            let mut last_granule_bits = 0i32;
            let mut gr = gfc.cfg.mode_gr - 1;
            while gr >= 0 && last_granule_bits == 0 {
                let mut ch = gfc.cfg.channels_out - 1;
                while ch >= 0 && last_granule_bits == 0 {
                    let gi = &f.tt[gr as usize][ch as usize];
                    last_granule_bits = gi.huffman.part2_3_length + gi.quant.part2_length;
                    ch -= 1;
                }
                gr -= 1;
            }
            if last_granule_bits > 0 && available - bits + last_granule_bits < 32 {
                // Retry with four fewer bytes available. Offset
                // the value curve so each physical reservoir level
                // keeps its cost.
                let offset = Min(4, st.rcap0);
                st.est_b_ratio = previous_est;
                st.rdoq_D_ratio = previous_rdoq;
                bits = fq_frame_solve(
                    gfc,
                    &st.p,
                    &mut st.sc,
                    &mut f,
                    budget,
                    &st.V[st.Vfut][offset as usize..],
                    st.r0 - 4,
                    st.rcap0 - offset,
                    &mut st.est_b_ratio,
                    &mut st.rdoq_D_ratio,
                    &mut l2_used,
                    &mut d_used,
                );
            }
        }
    }
    if st.p.hyst != 0.0f32 || st.p.nn_scale > 0.0f32 {
        let last_gr = gfc.cfg.mode_gr - 1;
        for ch in 0..gfc.cfg.channels_out {
            let gi1 = f.tt[last_gr as usize][ch as usize];
            let u1_idx = (last_gr * 2 + ch) as usize;
            if f.units[u1_idx].active != 0 && f.units[u1_idx].is_short == 0 {
                let mut bb = 0;
                while bb < f.units[u1_idx].nb && bb < 22 {
                    let mut nz = 0i32;
                    let mut ii = f.units[u1_idx].start[bb as usize];
                    while ii < f.units[u1_idx].start[(bb + 1) as usize] {
                        if gi1.quant.l3_enc[ii as usize] != 0 {
                            nz = 1;
                            break;
                        }
                        ii += 1;
                    }
                    st.prev_coded[ch as usize][bb as usize] = nz as u8;
                    bb += 1;
                }
            }
        }
        st.prev_coded_ok = 1;
    }
    st.l2_last = l2_used;
    if (st.nout < 8 || (st.nout & 3) == 0) && bits > 0 && d_used > 0.0f32 {
        let lam_u = 2.0f64.powf(l2_used) as f32;
        let mut pb_u = [0.0f32; 1];
        let mut pd_u = [0.0f32; 1]; // C pD_u
        fq_proxy_frame_batch(gfc, &st.p, &f, &[lam_u], 1, &mut pb_u, &mut pd_u);
        if pb_u[0] > 32.0f32 {
            let rb_u = bits as f32 / pb_u[0];
            if rb_u > 0.70f32 && rb_u < 1.50f32 {
                st.proxy_b_ratio = 0.92f32 * st.proxy_b_ratio + 0.08f32 * rb_u;
            }
        }
        if pd_u[0] > 1e-8f32 {
            let rd_u = d_used / pd_u[0]; // C rD_u
            if rd_u > 0.50f32 && rd_u < 2.00f32 {
                st.proxy_D_ratio = 0.92f32 * st.proxy_D_ratio + 0.08f32 * rd_u;
            }
        }
    }
    if st.p.verbose > 1 {
        eprint!(
            "fr {} resv={} budget={} bits={} npts={} pt=[{}@{:.1} .. {}@{:.1}] l2={:.2} D={:.4}\n",
            st.nout,
            gfc.sv_enc.ResvSize,
            budget,
            bits,
            f.npts,
            f.pt_bits[0],
            f.pt_l2[0],
            f.pt_bits[(f.npts - 1) as usize],
            f.pt_l2[(f.npts - 1) as usize],
            l2_used,
            d_used
        );
    }
    for gr in 0..gfc.cfg.mode_gr {
        for ch in 0..gfc.cfg.channels_out {
            gfc.l3_side.tt[gr as usize][ch as usize] = f.tt[gr as usize][ch as usize];
            st.sumPart2 += f.tt[gr as usize][ch as usize].quant.part2_length as f64;
            st.sumShort +=
                (f.tt[gr as usize][ch as usize].granule.block_type == SHORT_TYPE) as i32 as f64;
        }
    }
    {
        // the search has decided what is shared (nothing unless
        // "scfsi" is on); mark it for the bitstream. LAME's own
        // finalization is not used: its scfsi_calc would share
        // scalefactors regardless of the option.
        for ch in 0..gfc.cfg.channels_out {
            for cl in 0..4 {
                gfc.l3_side.scfsi[ch as usize][cl] = if st.p.scfsi != 0 {
                    (f.share[ch as usize] >> cl) & 1
                } else {
                    0
                };
                if gfc.l3_side.scfsi[ch as usize][cl] != 0 {
                    for b in scfsi_band[cl]..scfsi_band[cl + 1] {
                        gfc.l3_side.tt[1][ch as usize].quant.scalefac[b as usize] = SCALEFAC_SCFSI;
                    }
                }
            }
            for gr in 0..gfc.cfg.mode_gr {
                let gi = gfc.l3_side.tt[gr as usize][ch as usize];
                ResvAdjust(gfc, &gi);
            }
        }
    }
    for ch in 0..gfc.cfg.channels_out {
        for gr in 0..4 {
            st.sumScfsi += gfc.l3_side.scfsi[ch as usize][gr] as f64;
        }
    }
    st.sumLR += (f.mode_ext != MPG_MD_MS_LR) as i32 as f64;
    if st.p.reset_frame > 0 && st.nout == (st.p.reset_frame - 1) as i64 {
        gfc.sv_enc.ResvMax = 0; // pad out what is left so the next
                                // frame starts with an empty reservoir
    }
    st.sumD += d_used as f64;
    st.sumBits += bits as f64;
    st.sumBudget += f.mean_bits as f64;
    st.nout += 1;
    put_frame(&mut st, head_idx, f);
    st.head = (st.head + 1) % st.cap;
    st.count -= 1;
    ResvFrameEnd(gfc, mean_bits);
    gfc.flame = Some(st);
}
