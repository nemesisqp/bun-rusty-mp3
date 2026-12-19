//! Port of the scalefactor search chunk of
//! libmp3lame/flame_quant.h (lines 5951-7197): `fq_set_lambda`,
//! `fq_cost`, `fq_best_sf`, `fq_min_tables`, `fq_row`,
//! `fqi_search`, `fq_search`, plus the `fq_cap*`/`fq_scale_*`/
//! `fq_slen*` tables (lines 6249-6255).
//!
//! Only the scalar C paths are ported. The `FQ_NEON` (and
//! `FQ_NEON && FQ_A64`) variants are skipped: mostly the same
//! values lane-wise (min/select/add per element), though the
//! short-block NEON path reassociates a few sums and the
//! register-fused NEON `fq_min_tables` paths store only the
//! slices `fqi_search` reads, leaving the rest of those rows
//! stale where the scalar path fills them. Nothing reads the
//! difference. One numerical note: NEON `vfmaq_f32` is a fused
//! multiply-add (one rounding) where scalar C `d + lambda * q`
//! rounds twice; the scalar form is what is ported here,
//! matching the generic C build.
//!
//! C pointer parameters become references/slices: `sf0` is
//! `Option<&[i32]>` (NULL = no first-granule scalefactors to
//! share), `fq_best_sf`'s nullable `sf_out` is
//! `Option<&mut i32>`, and `fq_row` returns the row as a slice
//! that callers offset with `[off..]`, as C offsets the pointer.

#![allow(non_upper_case_globals)]

use super::{FqChoice, FqScratch, FqUnit, FQ_BIG, FQ_GMAX, FQ_MOFF, FQ_MW_L, FQ_NV};
use crate::quantize_pvt::pretab;
use crate::tables::scfsi_band;
use crate::types::{FlameParams, Min};

/// Port of `fq_cap1` (flame_quant.h:6249): largest scalefactor
/// for slen1 of 0..4 bits.
pub const fq_cap1: [i32; 5] = [0, 1, 3, 7, 15];
/// Port of `fq_cap2` (flame_quant.h:6250): largest scalefactor
/// for slen2 of 0..3 bits.
pub const fq_cap2: [i32; 4] = [0, 1, 3, 7];
/// Port of `fq_scale_long` (flame_quant.h:6251): scalefactor
/// bits per `comp` value, long blocks.
pub const fq_scale_long: [i32; 16] = [
    0, 10, 20, 30, 33, 21, 31, 41, 32, 42, 52, 43, 53, 63, 64, 74,
];
/// Port of `fq_scale_short` (flame_quant.h:6252): scalefactor
/// bits per `comp` value, short blocks.
pub const fq_scale_short: [i32; 16] = [
    0, 18, 36, 54, 54, 36, 54, 72, 54, 72, 90, 72, 90, 108, 108, 126,
];
/// Port of `fq_scale_mixed` (flame_quant.h:6253): scalefactor
/// bits per `comp` value, mixed blocks.
pub const fq_scale_mixed: [i32; 16] = [
    0, 18, 36, 54, 51, 35, 53, 71, 52, 70, 88, 69, 87, 105, 104, 122,
];
/// Port of `fq_slen1` (flame_quant.h:6254): slen1 per `comp`
/// value.
pub const fq_slen1: [i32; 16] = [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
/// Port of `fq_slen2` (flame_quant.h:6255): slen2 per `comp`
/// value.
pub const fq_slen2: [i32; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3];

/// Port of `fq_set_lambda()` (flame_quant.h:5951-6239): fill
/// each band's cost table `C` (and winning rounding variant
/// `var`) at this lambda, capped at the zeroed-band cost, and
/// record `sbest`, the largest unconstrained best step of a
/// nonzero band. `fp` is unused in C too; kept for signature
/// parity with the call sites.
pub fn fq_set_lambda(_fp: &FlameParams, u: &mut FqUnit, lambda: f32) {
    let mut sbest: i32 = -1000;
    let lam_pen = if u.hcap_u > 0.0 && lambda > u.hcap_u {
        u.hcap_u
    } else {
        lambda
    };
    let lpks = lam_pen * u.ks;
    let dl = lambda - lpks;
    let fast_p = lpks == lambda;
    for b in 0..u.nb {
        let bu = b as usize;
        let pz = u.pz[bu];
        let cz = u.dz[bu] + lpks * pz;
        let mut best = cz;
        let mut kb: i32 = 0;
        let km = u.kmax[bu];
        let hv = u.has_v[bu];
        let has_p = pz > 0.0;
        let one_term = !has_p || fast_p;
        u.C[bu][0] = cz;
        u.var[bu][0] = 0;
        if km <= 1 {
            continue;
        }
        /* Unified v0 pass over [1..km) + sparse [vk_lo, vk_hi)
        overlay for active variants only */
        {
            if hv != 0 {
                for zi in 1..km {
                    u.var[bu][zi as usize] = 0;
                }
            }
            if one_term {
                for k in 1..km {
                    let ku = k as usize;
                    let q0 = if has_p {
                        u.fbp[0][bu][ku]
                    } else {
                        u.fb[0][bu][ku]
                    };
                    let c = u.dist[0][bu][ku] + lambda * q0;
                    u.C[bu][ku] = if c < cz { c } else { cz };
                    if c < best {
                        best = c;
                        kb = k;
                    }
                }
                if hv != 0 {
                    for vx in 1..FQ_NV {
                        if (hv >> vx) & 1 == 0 {
                            continue;
                        }
                        let mut k_lo = u.vk_lo[vx][bu] as i32;
                        let mut k_hi = u.vk_hi[vx][bu] as i32;
                        if k_lo < 1 {
                            k_lo = 1;
                        }
                        if k_hi > km {
                            k_hi = km;
                        }
                        if k_lo >= k_hi {
                            continue;
                        }
                        for k in k_lo..k_hi {
                            let ku = k as usize;
                            let qx = if has_p {
                                u.fbp[vx][bu][ku]
                            } else {
                                u.fb[vx][bu][ku]
                            };
                            let cx = u.dist[vx][bu][ku] + lambda * qx;
                            if cx < u.C[bu][ku] {
                                u.C[bu][ku] = cx;
                                u.var[bu][ku] = vx as u8;
                                if cx < best || (cx == best && k < kb) {
                                    best = cx;
                                    kb = k;
                                }
                            }
                        }
                    }
                }
            } else {
                for k in 1..km {
                    let ku = k as usize;
                    let c = u.dist[0][bu][ku] + dl * u.fb[0][bu][ku] + lpks * u.fbp[0][bu][ku];
                    u.C[bu][ku] = if c < cz { c } else { cz };
                    if c < best {
                        best = c;
                        kb = k;
                    }
                }
                if hv != 0 {
                    for vx in 1..FQ_NV {
                        if (hv >> vx) & 1 == 0 {
                            continue;
                        }
                        let mut k_lo = u.vk_lo[vx][bu] as i32;
                        let mut k_hi = u.vk_hi[vx][bu] as i32;
                        if k_lo < 1 {
                            k_lo = 1;
                        }
                        if k_hi > km {
                            k_hi = km;
                        }
                        if k_lo >= k_hi {
                            continue;
                        }
                        for k in k_lo..k_hi {
                            let ku = k as usize;
                            let cx = u.dist[vx][bu][ku]
                                + dl * u.fb[vx][bu][ku]
                                + lpks * u.fbp[vx][bu][ku];
                            if cx < u.C[bu][ku] {
                                u.C[bu][ku] = cx;
                                u.var[bu][ku] = vx as u8;
                                if cx < best || (cx == best && k < kb) {
                                    best = cx;
                                    kb = k;
                                }
                            }
                        }
                    }
                }
            }
            if kb > 0 && u.szero[bu] - kb > sbest {
                sbest = u.szero[bu] - kb;
            }
        }
    }
    u.sbest = sbest;
}

/// Port of `fq_cost()` (flame_quant.h:6241-6247): cost of band
/// `b` at quantizer step `s`; steps outside the table cost as
/// the zeroed band.
pub fn fq_cost(u: &FqUnit, b: i32, s: i32) -> f32 {
    let bu = b as usize;
    let k = u.szero[bu] - s;
    if k <= 0 || k >= u.kmax[bu] {
        return u.C[bu][0];
    }
    u.C[bu][k as usize]
}

/// Port of `fq_best_sf()` (flame_quant.h:6258-6272): best
/// scalefactor <= `cap` for one band; `base` = step at
/// scalefactor 0. Returns its cost and, if `sf_out` is given,
/// the scalefactor.
pub fn fq_best_sf(
    u: &FqUnit,
    b: i32,
    base: i32,
    mult: i32,
    cap: i32,
    sf_out: Option<&mut i32>,
) -> f32 {
    let mut best = FQ_BIG;
    let mut bsf = 0;
    for sf in 0..=cap {
        let c = fq_cost(u, b, base - mult * sf);
        if c < best {
            best = c;
            bsf = sf;
        }
    }
    if let Some(sf_out) = sf_out {
        *sf_out = bsf;
    }
    best
}

/// Fill one band's rows of the scratch tables; the inner body
/// of `fq_min_tables()` (flame_quant.h:6408-6528), generic over
/// the row width so `M_long` and `M_short` share it. `njb` is
/// the level-0 length for this band, `j1..j2` the part inside
/// the unit's table, `k0` the table entry at j = 0.
#[allow(clippy::too_many_arguments)]
fn fq_min_tables_band<const W: usize>(
    rows: &mut [[f32; W]; 9],
    u: &FqUnit,
    b: i32,
    k0: i32,
    njb: i32,
    j1: i32,
    j2: i32,
    ng: i32,
) {
    let bu = b as usize;
    let c0 = u.C[bu][0];
    {
        let e = &mut rows[0];
        for j in 0..j1 {
            e[j as usize] = c0;
        }
        for j in j1..j2 {
            e[j as usize] = u.C[bu][(k0 + j) as usize];
        }
        for j in j2..njb {
            e[j as usize] = c0;
        }
    }
    if b < u.nsf {
        let ncap = if u.is_short != 0 {
            if b < u.sfbdivide {
                4
            } else {
                3
            }
        } else if b < 11 {
            4
        } else {
            3
        };
        for mi in 0..2 {
            let mut n = [0i32; 5];
            n[ncap as usize] = ng
                + if u.is_short != 0 {
                    56
                } else {
                    (2 << mi) * pretab[bu]
                };
            let mut c = ncap;
            while c > 1 {
                n[(c - 1) as usize] = n[c as usize] + ((2 << mi) << (c - 1));
                c -= 1;
            }
            for c in 1..=ncap {
                let off = (2 << mi) << (c - 1);
                let srow = if c == 1 { 0 } else { mi * 4 + c - 1 } as usize;
                let drow = (mi * 4 + c) as usize;
                let nc = n[c as usize];
                // srow < drow always, so split there.
                let (lo, hi) = rows.split_at_mut(drow);
                let src = &lo[srow];
                let m = &mut hi[0];
                for j in 0..nc {
                    let ju = j as usize;
                    m[ju] = if src[ju] < src[ju + off as usize] {
                        src[ju]
                    } else {
                        src[ju + off as usize]
                    };
                }
            }
        }
    }
}

/// Port of `fq_min_tables()` (flame_quant.h:6283-6530). Fills
/// the tables of the scratch. They are indexed by
/// j = ghi - step, so a lower step (a higher scalefactor) is a
/// higher index. Level 0 is the cost of the band at the step;
/// level c is the lowest cost over the scalefactors
/// 0 .. fq_cap1[c] when scalefactor 0 gives the step. `nj`
/// entries of level 0 are filled. The search reads `ng` entries
/// of the other levels, from an offset that is at most the
/// preemphasis (long blocks) or the largest subblock gain
/// (short blocks); each level is as long as that and the levels
/// above it need. Returns the mask of bands that are not
/// identically the zeroed cost across the reachable gain
/// window.
pub fn fq_min_tables(u: &FqUnit, sc: &mut FqScratch, ghi: i32, nj: i32, ng: i32) -> u64 {
    let use_l = u.is_short == 0 && u.nb <= 22 && nj <= FQ_MW_L as i32;
    let mut active_mask: u64 = 0;
    sc.use_long_m = use_l as i32;
    for b in 0..u.nb {
        let bu = b as usize;
        let k0 = u.szero[bu] - ghi; /* table entry at j = 0 */
        let mut njb = nj;
        if u.kmax[bu] <= 1 {
            continue;
        }
        if u.is_short == 0 {
            if b >= u.nsf {
                njb = ng;
            } else if b >= 11 {
                njb = Min(nj, ng + 32 + 4 * pretab[bu]);
            } else {
                njb = Min(nj, ng + 64);
            }
        }
        let mut j1 = 1 - k0;
        let mut j2 = u.kmax[bu] - k0; /* j1 <= j < j2 is inside the table */
        if j1 < 0 {
            j1 = 0;
        }
        if j1 > njb {
            j1 = njb;
        }
        if j2 > njb {
            j2 = njb;
        }
        if j2 <= j1 {
            continue; /* band is identically c0 across entire reachable gain window */
        }
        active_mask |= 1u64 << b;
        if use_l {
            fq_min_tables_band(&mut sc.M_long[bu], u, b, k0, njb, j1, j2, ng);
        } else {
            fq_min_tables_band(&mut sc.M_short[bu], u, b, k0, njb, j1, j2, ng);
        }
    }
    active_mask
}

/// Port of `fq_row()` (flame_quant.h:6532-6537): the row of
/// level `c` of band `b` for the multiplier index `mi`.
pub fn fq_row(sc: &FqScratch, mi: i32, c: i32, b: i32) -> &[f32] {
    let row = if c == 0 { 0 } else { mi * 4 + c } as usize;
    if sc.use_long_m != 0 {
        &sc.M_long[b as usize][row]
    } else {
        &sc.M_short[b as usize][row]
    }
}

/// Port of `fqi_search()` (flame_quant.h:6544-7189). The search
/// proper. `gfix` is the number of global gains the vector
/// loops run over if it is known when compiling (the loops then
/// need no counters), or 0; returns 0 if the unit has more
/// gains than that. Only the scalar loops are ported (see the
/// module comment); `gfix` still bounds the gain window the
/// same way, it just no longer selects a vector path.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::erasing_op)] // C form kept: lambda * (i * 0)
pub fn fqi_search(
    fp: &FlameParams,
    u: &FqUnit,
    sc: &mut FqScratch,
    lambda: f32,
    sf0: Option<&[i32]>,
    zero0_mask: u32,
    slen1_0: i32,
    slen2_0: i32,
    out: &mut FqChoice,
    gfix: i32,
) -> i32 {
    let mut best_j = FQ_BIG;

    *out = FqChoice::default();
    out.g = 210;
    if u.sbest <= -1000 {
        /* everything is zero */
        for b in 0..u.nb {
            out.D += u.dz[b as usize];
        }
        return 1;
    }
    let mut glo = u.sbest - fp.gdown;
    let mut ghi = u.sbest + fp.gup;
    if glo < 0 {
        glo = 0;
    }
    if ghi > 255 {
        ghi = 255;
    }
    if ghi - glo + 1 > FQ_GMAX as i32 {
        glo = ghi - FQ_GMAX as i32 + 1;
    }
    let g_count = ghi - glo + 1;
    if gfix != 0 && g_count > gfix {
        return 0;
    }
    let gp = if gfix != 0 { gfix } else { (g_count + 7) & !7 }; /* the loops over the gains run in whole vectors */
    {
        let active_mask = fq_min_tables(
            u,
            sc,
            ghi,
            gp + if u.is_short != 0 { 56 } else { 12 } + FQ_MOFF as i32,
            gp,
        );

        if u.is_short == 0 {
            /* sf0: the scalefactors of the first granule, which each of the four
            scfsi classes of bands may reuse at no cost in bits */
            let nshare = if sf0.is_some() { 16 } else { 1 };
            let npre = if (active_mask >> 11) & 0x3ff != 0 {
                2
            } else {
                1
            };
            let mut c3 = [0.0f32; FQ_GMAX];
            let mut z_const = 0.0f32;
            for b in 0..u.nb {
                if (active_mask >> b) & 1 == 0 {
                    z_const += u.C[b as usize][0];
                }
            }
            for jg in 0..gp {
                c3[jg as usize] = z_const;
            }
            for b in u.nsf..u.nb {
                if (active_mask >> b) & 1 == 0 {
                    continue;
                }
                let row = fq_row(sc, 0, 0, b);
                for jg in 0..gp {
                    c3[jg as usize] += row[jg as usize];
                }
            }
            for scale in 0..2 {
                let mult = 2 << scale;
                /* the sums over the bands for all global gains at once: jg = ghi - g */
                let mut t = [[[0.0f32; FQ_GMAX]; 5]; 4];
                let mut sh = [[0.0f32; FQ_GMAX]; 4];
                let mut h1 = [[0.0f32; FQ_GMAX]; 5];
                let mut s1 = [[0i32; FQ_GMAX]; 5];
                for pre in 0..npre {
                    /* the first two classes of bands have no preemphasis: what
                    was summed for them without it serves again */
                    for cl in if pre != 0 { 2 } else { 0 }..4 {
                        let nc = if cl < 2 { 5 } else { 4 };
                        for c in 0..nc {
                            for jg in 0..gp {
                                t[cl as usize][c as usize][jg as usize] = 0.0;
                            }
                        }
                        if sf0.is_some() {
                            for jg in 0..gp {
                                sh[cl as usize][jg as usize] = 0.0;
                            }
                        }
                        let mut b = scfsi_band[cl as usize];
                        while b < scfsi_band[cl as usize + 1] && b < u.nsf {
                            let bu = b as usize;
                            let off = mult * pre * pretab[bu];
                            if (active_mask >> b) & 1 != 0 {
                                for c in 0..nc {
                                    let row = &fq_row(sc, scale, c, b)[off as usize..];
                                    for jg in 0..gp {
                                        t[cl as usize][c as usize][jg as usize] += row[jg as usize];
                                    }
                                }
                                if let Some(sf0) = sf0 {
                                    let row = if (zero0_mask >> b) & 1 != 0 {
                                        &fq_row(
                                            sc,
                                            scale,
                                            if b < 11 { slen1_0 } else { slen2_0 },
                                            b,
                                        )[off as usize..]
                                    } else {
                                        &fq_row(sc, 0, 0, b)[(off + mult * sf0[bu]) as usize..]
                                    };
                                    for jg in 0..gp {
                                        sh[cl as usize][jg as usize] += row[jg as usize];
                                    }
                                }
                            }
                            b += 1;
                        }
                    }
                    /* the two halves of the bands (slen1 and slen2) share
                    independently: the best of each for every length */
                    {
                        let mut h2 = [[0.0f32; FQ_GMAX]; 4];
                        let mut jg_arr = [0.0f32; FQ_GMAX];
                        let mut s2 = [[0i32; FQ_GMAX]; 4];
                        let mut kg = [0i32; FQ_GMAX];
                        for i in 0..5 {
                            if pre != 0 {
                                break;
                            }
                            if nshare > 1 {
                                for jg in 0..gp {
                                    let ju = jg as usize;
                                    let mut hh = t[0][i as usize][ju]
                                        + t[1][i as usize][ju]
                                        + lambda * (i * 11) as f32;
                                    let v1 =
                                        sh[0][ju] + t[1][i as usize][ju] + lambda * (i * 5) as f32;
                                    let v2 =
                                        t[0][i as usize][ju] + sh[1][ju] + lambda * (i * 6) as f32;
                                    let v3 = sh[0][ju] + sh[1][ju] + lambda * (i * 0) as f32;
                                    let mut ss = 0;
                                    ss = if v1 < hh { 1 } else { ss };
                                    hh = if v1 < hh { v1 } else { hh };
                                    ss = if v2 < hh { 2 } else { ss };
                                    hh = if v2 < hh { v2 } else { hh };
                                    ss = if v3 < hh { 3 } else { ss };
                                    hh = if v3 < hh { v3 } else { hh };
                                    h1[i as usize][ju] = hh;
                                    s1[i as usize][ju] = ss;
                                }
                            } else {
                                for jg in 0..gp {
                                    let ju = jg as usize;
                                    h1[i as usize][ju] = t[0][i as usize][ju]
                                        + t[1][i as usize][ju]
                                        + lambda * (i * 11) as f32;
                                }
                            }
                        }
                        for i in 0..4 {
                            if nshare > 1 {
                                for jg in 0..gp {
                                    let ju = jg as usize;
                                    let mut hh = t[2][i as usize][ju]
                                        + t[3][i as usize][ju]
                                        + lambda * (i * 10) as f32;
                                    let v1 =
                                        sh[2][ju] + t[3][i as usize][ju] + lambda * (i * 5) as f32;
                                    let v2 =
                                        t[2][i as usize][ju] + sh[3][ju] + lambda * (i * 5) as f32;
                                    let v3 = sh[2][ju] + sh[3][ju] + lambda * (i * 0) as f32;
                                    let mut ss = 0;
                                    ss = if v1 < hh { 1 } else { ss };
                                    hh = if v1 < hh { v1 } else { hh };
                                    ss = if v2 < hh { 2 } else { ss };
                                    hh = if v2 < hh { v2 } else { hh };
                                    ss = if v3 < hh { 3 } else { ss };
                                    hh = if v3 < hh { v3 } else { hh };
                                    h2[i as usize][ju] = hh;
                                    s2[i as usize][ju] = ss;
                                }
                            } else {
                                for jg in 0..gp {
                                    let ju = jg as usize;
                                    h2[i as usize][ju] = t[2][i as usize][ju]
                                        + t[3][i as usize][ju]
                                        + lambda * (i * 10) as f32;
                                }
                            }
                        }
                        /* the best pair of lengths for every global gain; c3[jg] hoisted out of k-loop */
                        {
                            for jg in 0..gp {
                                jg_arr[jg as usize] = FQ_BIG;
                                kg[jg as usize] = 0;
                            }
                            for k in 0..16 {
                                let a = &h1[fq_slen1[k as usize] as usize];
                                let bb = &h2[fq_slen2[k as usize] as usize];
                                for jg in 0..gp {
                                    let ju = jg as usize;
                                    let j = a[ju] + bb[ju];
                                    kg[ju] = if j < jg_arr[ju] { k } else { kg[ju] };
                                    jg_arr[ju] = if j < jg_arr[ju] { j } else { jg_arr[ju] };
                                }
                            }
                            for jg in 0..gp {
                                jg_arr[jg as usize] += c3[jg as usize];
                            }
                        }
                        for g in glo..=ghi {
                            if g + scale > 255 {
                                continue;
                            }
                            let jg = ghi - g;
                            if jg_arr[jg as usize] < best_j {
                                best_j = jg_arr[jg as usize];
                                out.g = g;
                                out.scale = scale;
                                out.pre = pre;
                                out.comp = kg[jg as usize];
                                out.share = if nshare > 1 {
                                    s1[fq_slen1[kg[jg as usize] as usize] as usize][jg as usize]
                                        | (s2[fq_slen2[kg[jg as usize] as usize] as usize]
                                            [jg as usize]
                                            << 2)
                                } else {
                                    0
                                };
                            }
                        }
                    }
                }
            }
            {
                let mult = 2 << out.scale;
                for b in 0..u.nb {
                    let bu = b as usize;
                    let mut sf = 0;
                    if b < u.nsf {
                        let cl = if b < 6 {
                            0
                        } else if b < 11 {
                            1
                        } else if b < 16 {
                            2
                        } else {
                            3
                        };
                        if (out.share >> cl) & 1 != 0 {
                            if (zero0_mask >> b) & 1 != 0 {
                                let base = out.g
                                    - if b < 11 {
                                        0
                                    } else {
                                        mult * out.pre * pretab[bu]
                                    };
                                let cap0 = if b < 11 {
                                    fq_cap1[slen1_0 as usize]
                                } else {
                                    fq_cap2[slen2_0 as usize]
                                };
                                fq_best_sf(u, b, base, mult, cap0, Some(&mut sf));
                            } else if let Some(sf0) = sf0 {
                                sf = sf0[bu];
                            }
                        } else if b < 11 {
                            fq_best_sf(
                                u,
                                b,
                                out.g,
                                mult,
                                fq_cap1[fq_slen1[out.comp as usize] as usize],
                                Some(&mut sf),
                            );
                        } else {
                            fq_best_sf(
                                u,
                                b,
                                out.g - mult * out.pre * pretab[bu],
                                mult,
                                fq_cap2[fq_slen2[out.comp as usize] as usize],
                                Some(&mut sf),
                            );
                        }
                    }
                    out.sf[bu] = sf;
                }
            }
        } else {
            let nl = u.nl;
            let sdiv = u.sfbdivide;
            let sbits_tab = if u.is_mixed != 0 {
                &fq_scale_mixed
            } else {
                &fq_scale_short
            };
            for scale in 0..2 {
                let mut wc = [[[[0.0f32; FQ_GMAX]; 4]; 5]; 3];
                let mut cl1 = [[0.0f32; FQ_GMAX]; 5];
                for c_l in 0..5 {
                    for jg in 0..gp {
                        cl1[c_l as usize][jg as usize] = 0.0;
                    }
                }
                for b in 0..nl {
                    if (active_mask >> b) & 1 == 0 {
                        continue;
                    }
                    for c_l in 0..5 {
                        let row = fq_row(sc, scale, c_l, b);
                        for jg in 0..gp {
                            cl1[c_l as usize][jg as usize] += row[jg as usize];
                        }
                    }
                }
                for w in 0..3 {
                    for i1 in 0..5 {
                        for i2 in 0..4 {
                            for jg in 0..gp {
                                wc[w as usize][i1 as usize][i2 as usize][jg as usize] = FQ_BIG;
                            }
                        }
                    }
                    for sbg in 0..8 {
                        let mut c1 = [[0.0f32; FQ_GMAX]; 5];
                        let mut c2 = [[0.0f32; FQ_GMAX]; 4];
                        let mut c3 = [0.0f32; FQ_GMAX];
                        let off = 8 * sbg;
                        for jg in 0..gp {
                            let ju = jg as usize;
                            c1[0][ju] = 0.0;
                            c1[1][ju] = 0.0;
                            c1[2][ju] = 0.0;
                            c1[3][ju] = 0.0;
                            c1[4][ju] = 0.0;
                            c2[0][ju] = 0.0;
                            c2[1][ju] = 0.0;
                            c2[2][ju] = 0.0;
                            c2[3][ju] = 0.0;
                            c3[ju] = 0.0;
                        }
                        let mut b = nl + w;
                        while b < sdiv && b < u.nsf {
                            if (active_mask >> b) & 1 != 0 {
                                for c in 0..5 {
                                    let row = &fq_row(sc, scale, c, b)[off as usize..];
                                    for jg in 0..gp {
                                        c1[c as usize][jg as usize] += row[jg as usize];
                                    }
                                }
                            }
                            b += 3;
                        }
                        while b < u.nsf {
                            if (active_mask >> b) & 1 != 0 {
                                for c in 0..4 {
                                    let row = &fq_row(sc, scale, c, b)[off as usize..];
                                    for jg in 0..gp {
                                        c2[c as usize][jg as usize] += row[jg as usize];
                                    }
                                }
                            }
                            b += 3;
                        }
                        while b < u.nb {
                            if (active_mask >> b) & 1 != 0 {
                                let row = &fq_row(sc, 0, 0, b)[off as usize..];
                                for jg in 0..gp {
                                    c3[jg as usize] += row[jg as usize];
                                }
                            }
                            b += 3;
                        }
                        for i1 in 0..5 {
                            for i2 in 0..4 {
                                for jg in 0..gp {
                                    let ju = jg as usize;
                                    let cc = c1[i1 as usize][ju] + c2[i2 as usize][ju] + c3[ju];
                                    let t = &mut wc[w as usize][i1 as usize][i2 as usize][ju];
                                    *t = if cc < *t { cc } else { *t };
                                }
                            }
                        }
                    }
                }
                {
                    let mut jg_arr = [0.0f32; FQ_GMAX];
                    let mut kg = [0i32; FQ_GMAX];
                    for jg in 0..gp {
                        jg_arr[jg as usize] = FQ_BIG;
                        kg[jg as usize] = 0;
                    }
                    for k in 0..16 {
                        let i1 = fq_slen1[k as usize] as usize;
                        let i2 = fq_slen2[k as usize] as usize;
                        for jg in 0..gp {
                            let ju = jg as usize;
                            let j = cl1[i1][ju]
                                + wc[0][i1][i2][ju]
                                + wc[1][i1][i2][ju]
                                + wc[2][i1][i2][ju]
                                + lambda * sbits_tab[k as usize] as f32;
                            kg[ju] = if j < jg_arr[ju] { k } else { kg[ju] };
                            jg_arr[ju] = if j < jg_arr[ju] { j } else { jg_arr[ju] };
                        }
                    }
                    for g in glo..=ghi {
                        if g + scale > 255 {
                            continue;
                        }
                        let jg = ghi - g;
                        if jg_arr[jg as usize] < best_j {
                            best_j = jg_arr[jg as usize];
                            out.g = g;
                            out.scale = scale;
                            out.comp = kg[jg as usize];
                        }
                    }
                }
            }
            {
                let mult = 2 << out.scale;
                let s1_i = fq_slen1[out.comp as usize];
                let s2_i = fq_slen2[out.comp as usize];
                let cap1 = fq_cap1[s1_i as usize];
                let cap2 = fq_cap2[s2_i as usize];
                let jg_w = ghi - out.g;
                for b in 0..nl {
                    let mut sf = 0;
                    fq_best_sf(u, b, out.g, mult, cap1, Some(&mut sf));
                    out.sf[b as usize] = sf;
                }
                for w in 0..3 {
                    let mut bsbg = 0;
                    let mut bc = FQ_BIG;
                    for sbg in 0..8 {
                        let mut c = 0.0f32;
                        let idx_s = (jg_w + 8 * sbg) as usize;
                        let mut b = nl + w;
                        while b < sdiv && b < u.nsf {
                            if (active_mask >> b) & 1 != 0 {
                                c += fq_row(sc, out.scale, s1_i, b)[idx_s];
                            }
                            b += 3;
                        }
                        while b < u.nsf {
                            if (active_mask >> b) & 1 != 0 {
                                c += fq_row(sc, out.scale, s2_i, b)[idx_s];
                            }
                            b += 3;
                        }
                        while b < u.nb {
                            if (active_mask >> b) & 1 != 0 {
                                c += fq_row(sc, 0, 0, b)[idx_s];
                            }
                            b += 3;
                        }
                        if c < bc {
                            bc = c;
                            bsbg = sbg;
                        }
                    }
                    out.sbg[w as usize] = bsbg;
                    let mut b = nl + w;
                    while b < u.nb {
                        let mut sf = 0;
                        if b < sdiv && b < u.nsf {
                            fq_best_sf(u, b, out.g - 8 * bsbg, mult, cap1, Some(&mut sf));
                        } else if b < u.nsf {
                            fq_best_sf(u, b, out.g - 8 * bsbg, mult, cap2, Some(&mut sf));
                        }
                        out.sf[b as usize] = sf;
                        b += 3;
                    }
                }
            }
        }
    }

    /* the table entry of every band, estimated bits and distortion */
    {
        let mult = 2 << out.scale;
        let mut bits = if u.is_short != 0 {
            if u.is_mixed != 0 {
                fq_scale_mixed[out.comp as usize]
            } else {
                fq_scale_short[out.comp as usize]
            }
        } else {
            fq_scale_long[out.comp as usize]
        };
        let mut d = 0.0f32;
        for b in 0..u.nb {
            let bu = b as usize;
            let mut s = out.g;
            if u.is_short != 0 && b >= u.nl {
                s -= 8 * out.sbg[((b - u.nl) % 3) as usize];
            }
            if b < u.nsf {
                s -= mult
                    * (out.sf[bu]
                        + if u.is_short == 0 && out.pre != 0 {
                            pretab[bu]
                        } else {
                            0
                        });
            }
            let mut kk = u.szero[bu] - s;
            if kk <= 0 || kk >= u.kmax[bu] || u.C[bu][kk as usize] >= u.C[bu][0] {
                kk = 0;
            }
            out.k[bu] = kk;
            if kk == 0 {
                if b < u.nsf
                    && (out.share
                        >> if b < 6 {
                            0
                        } else if b < 11 {
                            1
                        } else if b < 16 {
                            2
                        } else {
                            3
                        })
                        & 1
                        == 0
                {
                    out.sf[bu] = 0;
                }
                d += u.dz[bu];
            } else {
                out.v[bu] = u.var[bu][kk as usize] as i32;
                bits += u.fb[out.v[bu] as usize][bu][kk as usize] as i32;
                d += u.dist[out.v[bu] as usize][bu][kk as usize];
            }
        }
        out.estbits = bits;
        out.D = d;
    }
    1
}

/// Port of `fq_search()` (flame_quant.h:7191-7197): try the
/// fixed-16-gain search first, fall back to the general one if
/// the unit has more gains than that.
#[allow(clippy::too_many_arguments)]
pub fn fq_search(
    fp: &FlameParams,
    u: &FqUnit,
    sc: &mut FqScratch,
    lambda: f32,
    sf0: Option<&[i32]>,
    zero0_mask: u32,
    slen1_0: i32,
    slen2_0: i32,
    out: &mut FqChoice,
) {
    if fqi_search(
        fp, u, sc, lambda, sf0, zero0_mask, slen1_0, slen2_0, out, 16,
    ) == 0
    {
        fqi_search(fp, u, sc, lambda, sf0, zero0_mask, slen1_0, slen2_0, out, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FqUnit/FqScratch are hundreds of KB; debug construction
    /// of `Box::default()` still uses stack temporaries, so run
    /// the heavy tests on a big-stack thread.
    fn run_big(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(f)
            .expect("spawn test thread")
            .join()
            .expect("test thread panicked");
    }

    fn unit_with_band() -> Box<FqUnit> {
        let mut u = Box::<FqUnit>::default();
        u.nb = 1;
        u.nsf = 1;
        u.szero[0] = 100;
        u.kmax[0] = 5;
        u.C[0][0] = 10.0;
        u.C[0][1] = 8.0;
        u.C[0][2] = 5.0;
        u.C[0][3] = 6.0;
        u.C[0][4] = 9.0;
        u
    }

    #[test]
    fn fq_cost_outside_table_is_zeroed_cost() {
        let u = unit_with_band();
        // k = szero - s: s=100 -> k=0, s=95 -> k=5 == kmax.
        assert_eq!(fq_cost(&u, 0, 100), 10.0);
        assert_eq!(fq_cost(&u, 0, 101), 10.0);
        assert_eq!(fq_cost(&u, 0, 95), 10.0);
        assert_eq!(fq_cost(&u, 0, 98), 5.0);
    }

    #[test]
    fn fq_best_sf_picks_lowest_cost_within_cap() {
        let u = unit_with_band();
        let mut sf = -1;
        // base 100, mult 2: sf 0..3 -> steps 100,98,96,94 ->
        // costs 10,5,9,10; best is sf=1.
        let c = fq_best_sf(&u, 0, 100, 2, 3, Some(&mut sf));
        assert_eq!(c, 5.0);
        assert_eq!(sf, 1);
        // cap 0 forces sf=0; sf_out may be omitted.
        assert_eq!(fq_best_sf(&u, 0, 100, 2, 0, None), 10.0);
    }

    #[test]
    fn fq_row_selects_level_and_width() {
        run_big(|| {
            let mut sc = Box::<FqScratch>::default();
            sc.use_long_m = 1;
            sc.M_long[2][0][0] = 1.0;
            sc.M_long[2][5][0] = 2.0; // mi=1, c=1 -> row 5
            sc.M_short[2][0][0] = 3.0;
            assert_eq!(fq_row(&sc, 0, 0, 2)[0], 1.0);
            assert_eq!(fq_row(&sc, 1, 1, 2)[0], 2.0);
            assert_eq!(fq_row(&sc, 0, 0, 2).len(), FQ_MW_L);
            sc.use_long_m = 0;
            assert_eq!(fq_row(&sc, 0, 0, 2)[0], 3.0);
        });
    }

    #[test]
    fn fq_set_lambda_caps_at_zeroed_and_sets_sbest() {
        run_big(|| {
            let fp = FlameParams::default();
            let mut u = unit_with_band();
            u.dz[0] = 4.0;
            u.pz[0] = 0.0;
            u.ks = 1.0;
            // dist falls, fb rises with k; lambda 0.5.
            for k in 1..5 {
                u.dist[0][0][k] = 4.0 - k as f32;
                u.fb[0][0][k] = 2.0 * k as f32;
            }
            fq_set_lambda(&fp, &mut u, 0.5);
            // cz = 4; c(k) = (4-k) + 0.5*2k = 4 for all k: never
            // below cz, kb stays 0, sbest stays -1000.
            assert_eq!(u.C[0][0], 4.0);
            assert_eq!(u.sbest, -1000);
            // lambda 0.25: c(k) = 4 - k/2, best k=4, sbest = 96.
            fq_set_lambda(&fp, &mut u, 0.25);
            assert_eq!(u.C[0][4], 2.0);
            assert_eq!(u.sbest, 96);
        });
    }

    #[test]
    fn fq_min_tables_level0_and_min_levels() {
        run_big(|| {
            let u = unit_with_band();
            let mut sc = Box::<FqScratch>::default();
            // ghi = szero -> k0 = 0, j1 = 1, j2 = kmax = 5.
            let mask = fq_min_tables(&u, &mut sc, 100, 16, 8);
            assert_eq!(mask, 1);
            assert_eq!(sc.use_long_m, 1);
            let row0 = fq_row(&sc, 0, 0, 0);
            assert_eq!(&row0[..6], &[10.0, 8.0, 5.0, 6.0, 9.0, 10.0]);
            // mi=0, c=1: min(row0[j], row0[j+2]).
            let row1 = fq_row(&sc, 0, 1, 0);
            assert_eq!(&row1[..4], &[5.0, 6.0, 5.0, 6.0]);
            // A band with kmax <= 1 is inactive.
            let mut u2 = unit_with_band();
            u2.kmax[0] = 1;
            assert_eq!(fq_min_tables(&u2, &mut sc, 100, 16, 8), 0);
        });
    }

    #[test]
    fn fq_search_all_zero_unit() {
        run_big(|| {
            let fp = FlameParams::default();
            let mut u = Box::<FqUnit>::default();
            u.nb = 2;
            u.nsf = 2;
            u.sbest = -1000;
            u.dz[0] = 1.5;
            u.dz[1] = 2.5;
            let mut sc = Box::<FqScratch>::default();
            let mut out = FqChoice::default();
            fq_search(&fp, &u, &mut sc, 0.1, None, 0, 0, 0, &mut out);
            assert_eq!(out.g, 210);
            assert_eq!(out.D, 4.0);
            assert_eq!(out.estbits, 0);
        });
    }

    #[test]
    fn fq_search_long_smoke() {
        run_big(|| {
            let fp = FlameParams {
                gdown: 4,
                gup: 4,
                ..FlameParams::default()
            };
            let mut u = unit_with_band();
            u.sbest = 98;
            u.dz[0] = 10.0;
            for k in 1..5 {
                u.dist[0][0][k] = 10.0 - 2.0 * k as f32;
                u.fb[0][0][k] = k as f32;
            }
            let mut sc = Box::<FqScratch>::default();
            let mut out = FqChoice::default();
            fq_search(&fp, &u, &mut sc, 0.1, None, 0, 0, 0, &mut out);
            assert!((94..=102).contains(&out.g), "g={}", out.g);
            assert!(out.estbits >= 0);
            assert!(out.D >= 0.0 && out.D <= 10.0);
        });
    }
}
