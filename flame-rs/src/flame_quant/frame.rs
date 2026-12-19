//! Port of flame_quant.h:9779-11688: frame evaluation
//! (`fq_frame_eval`, `fq_extend`), the proxy rate-distortion
//! evaluator (`fq_proxy_unit`, `fq_proxy_frame`,
//! `fq_proxy_frame_batch`), curve sampling (`fq_curve_l2`,
//! `fq_frame_points`) and reservoir DP planning
//! (`fq_build_dp_tables`, `fq_dp_step`, `fq_vp_fill`, `fq_plan`).
//!
//! NEON/SSE variants are skipped; the scalar C paths are ported.
//! They are claimed bit-exact vs the SIMD paths in the C comments
//! (fq_proxy_frame_batch, fq_dp_step), and the A64-only upward
//! pre-batch in `fq_frame_points` only reorders evaluation of the
//! same lambdas, so the scalar port keeps the same values.
//! `fq_proxy_unit`/`fq_proxy_frame` sit under `#ifdef FQ_CHECK`
//! in C; they are ported unconditionally here (the batch
//! evaluator's FQ_CHECK self-check block is not). C out-pointers
//! become `&mut` parameters; C pointer-into-array arguments
//! (`vp` in the DP, `Vfut`) become a base offset / row index as
//! documented per function.

use super::build::fq_build;
use super::rdoq::{fq_rdoq, fq_realize};
use super::search::{
    fq_cap1, fq_cap2, fq_cost, fq_scale_long, fq_search, fq_set_lambda, fq_slen1, fq_slen2,
};
use super::{
    FqChoice, FqFrame, FqScratch, FqState, FqUnit, FQ_BIG, FQ_DEEPER, FQ_DENSE, FQ_NS, FQ_NV,
    FQ_PTS, FQ_SPARSE, FQ_SUB,
};
use crate::quantize_pvt::pretab;
use crate::tables::scfsi_band;
use crate::types::{
    FlameParams, LameInternalFlags, Max, Min, MpegChannelMode, MAX_BITS_PER_CHANNEL, SFBMAX,
    SHORT_TYPE,
};

/// Port of `fq_frame_eval()` (flame_quant.h:9780-10018):
/// quantizes all units of a frame at one lambda into `f.tt`;
/// returns the bits, with distortion in `d_out` and feasibility
/// in `ok_out`. `use_rdoq` < 0 is search-only (estimated bits),
/// > 0 enables RDOQ when `fp.rdoq` allows.
#[allow(clippy::too_many_arguments)]
pub fn fq_frame_eval(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    sc: &mut FqScratch,
    f: &mut FqFrame,
    l2: f64,
    ks: f32,
    d_out: &mut f32,
    ok_out: &mut i32,
    use_rdoq: i32,
) -> i32 {
    let cfg = &gfc.cfg;
    let lambda = 2.0f64.powf(l2) as f32;
    let search_only = use_rdoq < 0;
    let do_rdoq = if use_rdoq > 0 && fp.rdoq > 0 {
        use_rdoq
    } else {
        0
    };
    let mut bits = 0;
    let mut ok = 1;
    let mut d = 0.0f32;
    // Disjoint field borrows for realize/RDOQ below.
    let FqFrame {
        tt,
        xrpow,
        units,
        share,
        ..
    } = f;
    share[0] = 0;
    share[1] = 0;
    sc.same = 1;
    for ch in 0..cfg.channels_out {
        let mut c_gr: [FqChoice; 2] = [FqChoice::default(); 2];
        let mut b_gr = [0; 2];
        let mut d_gr = [0.0f32; 2];
        let mut realized_gr = [0; 2];
        let mut zero0_mask: u32 = 0;
        let mut slen1_0 = 0;
        let mut slen2_0 = 0;
        // Phase 1: search both granules and apply joint gr0/gr1
        // scfsi BEFORE realizing/RDOQ.
        for gr in 0..cfg.mode_gr {
            let uidx = (gr * 2 + ch) as usize;
            if units[uidx].active == 0 {
                continue;
            }
            // C `const int *sf0`: granule 0's scalefactors, copied
            // so the search can borrow granule 1's choice mutably;
            // granule 0's sf is not written during that search.
            let mut sf0: Option<[i32; SFBMAX]> = None;
            if gr == 1
                && fp.scfsi != 0
                && tt[0][ch as usize].granule.block_type != SHORT_TYPE
                && tt[1][ch as usize].granule.block_type != SHORT_TYPE
                && units[ch as usize].active != 0
            {
                // Compute exact tightened scalefac_compress for
                // gr0 (same logic as fq_realize).
                let u0 = &units[ch as usize];
                let c0 = &c_gr[0];
                let (mut s1, mut s2) = (0, 0);
                let mut comp0 = c0.comp;
                let mut p2 = fq_slen1[comp0 as usize] * 11 + fq_slen2[comp0 as usize] * 10;
                for bi in 0..u0.nsf {
                    if bi < 11 {
                        s1 = Max(s1, c0.sf[bi as usize]);
                    } else {
                        s2 = Max(s2, c0.sf[bi as usize]);
                    }
                }
                for ii in 0..16 {
                    if s1 <= fq_cap1[fq_slen1[ii as usize] as usize]
                        && s2 <= fq_cap2[fq_slen2[ii as usize] as usize]
                        && fq_slen1[ii as usize] * 11 + fq_slen2[ii as usize] * 10 < p2
                    {
                        comp0 = ii;
                        p2 = fq_slen1[ii as usize] * 11 + fq_slen2[ii as usize] * 10;
                    }
                }
                sf0 = Some(c0.sf);
                slen1_0 = fq_slen1[comp0 as usize];
                slen2_0 = fq_slen2[comp0 as usize];
            }
            units[uidx].ks = ks;
            fq_set_lambda(fp, &mut units[uidx], lambda);
            fq_search(
                fp,
                &units[uidx],
                sc,
                lambda,
                sf0.as_ref().map(|a| &a[..]),
                zero0_mask,
                slen1_0,
                slen2_0,
                &mut c_gr[gr as usize],
            );
            if gr == 0 {
                zero0_mask = 0;
                if units[uidx].is_short == 0 {
                    let u = &units[uidx];
                    let mut bi = 0;
                    while bi < u.nsf && bi < 21 {
                        if c_gr[0].k[bi as usize] == 0 {
                            zero0_mask |= 1u32 << bi;
                        }
                        bi += 1;
                    }
                }
            }
            if gr == 1 {
                share[ch as usize] = c_gr[1].share;
                // If scfsi reused zeroed bands of gr0, copy their
                // sf back to gr0 BEFORE realize.
                if sf0.is_some() && c_gr[1].share != 0 {
                    for bi in 0..units[uidx].nsf {
                        let cl = if bi < 6 {
                            0
                        } else if bi < 11 {
                            1
                        } else if bi < 16 {
                            2
                        } else {
                            3
                        };
                        if ((c_gr[1].share >> cl) & 1) != 0 && ((zero0_mask >> bi) & 1) != 0 {
                            c_gr[0].sf[bi as usize] = c_gr[1].sf[bi as usize];
                        }
                    }
                }
            }
            // Joint gr0/gr1 scfsi optimization.
            if gr == 1 && fp.scfsi != 0 && sf0.is_some() && units[ch as usize].active != 0 {
                let u0idx = ch as usize;
                let m0 = 2 << c_gr[0].scale;
                let m1 = 2 << c_gr[1].scale;
                let mut changed = 0;
                for cl in 0..4 {
                    let b_lo = scfsi_band[cl as usize];
                    let b_hi = Min(scfsi_band[cl as usize + 1], units[uidx].nsf);
                    let cap0 = if cl < 2 {
                        fq_cap1[slen1_0 as usize]
                    } else {
                        fq_cap2[slen2_0 as usize]
                    };
                    let mut sf_opt = [0; SFBMAX];
                    let (mut cur_c, mut new_c) = (0.0f32, 0.0f32);
                    let new_share = c_gr[1].share | (1 << cl);
                    let (old_p2, new_p2);
                    {
                        let c_share = c_gr[1].share;
                        let o_n1 = (if (c_share & 1) != 0 { 0 } else { 6 })
                            + (if (c_share & 2) != 0 { 0 } else { 5 });
                        let o_n2 = (if (c_share & 4) != 0 { 0 } else { 5 })
                            + (if (c_share & 8) != 0 { 0 } else { 5 });
                        let n_n1 = (if (new_share & 1) != 0 { 0 } else { 6 })
                            + (if (new_share & 2) != 0 { 0 } else { 5 });
                        let n_n2 = (if (new_share & 4) != 0 { 0 } else { 5 })
                            + (if (new_share & 8) != 0 { 0 } else { 5 });
                        let (mut os1, mut os2, mut ns1, mut ns2) = (0, 0, 0, 0);
                        for bi in 0..units[uidx].nsf {
                            let bcl = if bi < 6 {
                                0
                            } else if bi < 11 {
                                1
                            } else if bi < 16 {
                                2
                            } else {
                                3
                            };
                            if ((c_share >> bcl) & 1) == 0 {
                                if bi < 11 {
                                    os1 = Max(os1, c_gr[1].sf[bi as usize]);
                                } else {
                                    os2 = Max(os2, c_gr[1].sf[bi as usize]);
                                }
                            }
                            if ((new_share >> bcl) & 1) == 0 {
                                if bi < 11 {
                                    ns1 = Max(ns1, c_gr[1].sf[bi as usize]);
                                } else {
                                    ns2 = Max(ns2, c_gr[1].sf[bi as usize]);
                                }
                            }
                        }
                        let (mut op2, mut np2) = (999, 999);
                        for ii in 0..16usize {
                            if os1 <= fq_cap1[fq_slen1[ii] as usize]
                                && os2 <= fq_cap2[fq_slen2[ii] as usize]
                            {
                                op2 = Min(op2, fq_slen1[ii] * o_n1 + fq_slen2[ii] * o_n2);
                            }
                            if ns1 <= fq_cap1[fq_slen1[ii] as usize]
                                && ns2 <= fq_cap2[fq_slen2[ii] as usize]
                            {
                                np2 = Min(np2, fq_slen1[ii] * n_n1 + fq_slen2[ii] * n_n2);
                            }
                        }
                        old_p2 = op2;
                        new_p2 = np2;
                    }
                    for bi in b_lo..b_hi {
                        let base0 = c_gr[0].g - m0 * c_gr[0].pre * pretab[bi as usize];
                        let base1 = c_gr[1].g - m1 * c_gr[1].pre * pretab[bi as usize];
                        let mut bsf = c_gr[0].sf[bi as usize];
                        let mut bc = FQ_BIG;
                        cur_c += fq_cost(&units[u0idx], bi, base0 - m0 * c_gr[0].sf[bi as usize])
                            + fq_cost(&units[uidx], bi, base1 - m1 * c_gr[1].sf[bi as usize]);
                        for sf in 0..=cap0 {
                            let cc = fq_cost(&units[u0idx], bi, base0 - m0 * sf)
                                + fq_cost(&units[uidx], bi, base1 - m1 * sf);
                            if cc < bc {
                                bc = cc;
                                bsf = sf;
                            }
                        }
                        sf_opt[bi as usize] = bsf;
                        new_c += bc;
                    }
                    if new_c + lambda * ((new_p2 - old_p2) as f32) < cur_c - 1e-6f32 {
                        for bi in b_lo..b_hi {
                            c_gr[0].sf[bi as usize] = sf_opt[bi as usize];
                            c_gr[1].sf[bi as usize] = sf_opt[bi as usize];
                        }
                        c_gr[1].share = new_share;
                        changed = 1;
                    }
                }
                if changed != 0 {
                    for gg in 0..2 {
                        let ugidx = (gg * 2 + ch) as usize;
                        let mg = 2 << c_gr[gg as usize].scale;
                        let mut eb = fq_scale_long[c_gr[gg as usize].comp as usize];
                        let mut dg = 0.0f32;
                        for bi in 0..units[ugidx].nb {
                            let ug = &units[ugidx];
                            let cg = &mut c_gr[gg as usize];
                            let mut s = cg.g;
                            if bi < ug.nsf {
                                s -= mg
                                    * (cg.sf[bi as usize]
                                        + if cg.pre != 0 { pretab[bi as usize] } else { 0 });
                            }
                            let mut kk = ug.szero[bi as usize] - s;
                            if kk <= 0
                                || kk >= ug.kmax[bi as usize]
                                || ug.C[bi as usize][kk as usize] >= ug.C[bi as usize][0]
                            {
                                kk = 0;
                            }
                            cg.k[bi as usize] = kk;
                            if kk == 0 {
                                dg += ug.dz[bi as usize];
                            } else {
                                cg.v[bi as usize] = ug.var[bi as usize][kk as usize] as i32;
                                eb += ug.fb[cg.v[bi as usize] as usize][bi as usize][kk as usize]
                                    as i32;
                                dg += ug.dist[cg.v[bi as usize] as usize][bi as usize][kk as usize];
                            }
                        }
                        c_gr[gg as usize].estbits = eb;
                        c_gr[gg as usize].D = dg;
                    }
                    share[ch as usize] = c_gr[1].share;
                }
            }
            realized_gr[gr as usize] = 1;
        }
        // Phase 2: realize & (optionally) RDOQ each active
        // granule ONCE (or return estbits in search_only mode).
        if search_only {
            for gr in 0..cfg.mode_gr {
                let uidx = (gr * 2 + ch) as usize;
                if realized_gr[gr as usize] == 0 {
                    continue;
                }
                let mut eb = c_gr[gr as usize].estbits;
                if units[uidx].is_short == 0 && c_gr[gr as usize].share != 0 {
                    let sh = c_gr[gr as usize].share;
                    let n1 =
                        (if (sh & 1) != 0 { 0 } else { 6 }) + (if (sh & 2) != 0 { 0 } else { 5 });
                    let n2 =
                        (if (sh & 4) != 0 { 0 } else { 5 }) + (if (sh & 8) != 0 { 0 } else { 5 });
                    let old_p2 = fq_scale_long[c_gr[gr as usize].comp as usize];
                    let new_p2 = fq_slen1[c_gr[gr as usize].comp as usize] * n1
                        + fq_slen2[c_gr[gr as usize].comp as usize] * n2;
                    eb += new_p2 - old_p2;
                }
                sc.last[uidx] = c_gr[gr as usize];
                sc.last_valid[uidx] = 0;
                sc.last_hc_valid[uidx] = 0;
                if eb > MAX_BITS_PER_CHANNEL {
                    ok = 0;
                }
                bits += eb;
                d += c_gr[gr as usize].D;
            }
            continue;
        }
        for gr in 0..cfg.mode_gr {
            let uidx = (gr * 2 + ch) as usize;
            if realized_gr[gr as usize] == 0 {
                continue;
            }
            let (b, d_u);
            // C memcmp(c, last): derived PartialEq, which differs
            // from bitwise only for NaN/-0.0 in D.
            if sc.last_valid[uidx] != 0
                && sc.last_rdoq[uidx] == do_rdoq
                && c_gr[gr as usize] == sc.last[uidx]
                && (do_rdoq == 0 || sc.last_l2[uidx] == l2)
            {
                b = sc.last_bits[uidx];
                d_u = sc.last_D[uidx];
            } else {
                let mut bb = fq_realize(
                    gfc,
                    fp,
                    &mut tt[gr as usize][ch as usize],
                    &units[uidx],
                    &c_gr[gr as usize],
                    &xrpow[gr as usize][ch as usize],
                    (do_rdoq != 0) as i32,
                );
                let mut dd = c_gr[gr as usize].D;
                sc.last_hc_valid[uidx] = 0;
                if do_rdoq != 0 && bb <= MAX_BITS_PER_CHANNEL {
                    bb = fq_rdoq(
                        gfc,
                        fp,
                        &mut tt[gr as usize][ch as usize],
                        &units[uidx],
                        &c_gr[gr as usize],
                        &xrpow[gr as usize][ch as usize],
                        lambda,
                        ks,
                        &mut dd,
                        Some(&mut sc.last_hc[uidx]),
                        Some(&mut sc.last_lo[uidx]),
                        Some(&mut sc.last_bc[uidx]),
                        Some(&mut sc.last_hc_valid[uidx]),
                    );
                }
                sc.last[uidx] = c_gr[gr as usize];
                sc.last_bits[uidx] = bb;
                sc.last_D[uidx] = dd;
                sc.last_l2[uidx] = l2;
                sc.last_rdoq[uidx] = do_rdoq;
                sc.last_valid[uidx] = 1;
                sc.same = 0;
                b = bb;
                d_u = dd;
            }
            b_gr[gr as usize] = b;
            d_gr[gr as usize] = d_u;
        }
        for gr in 0..cfg.mode_gr {
            if realized_gr[gr as usize] == 0 {
                continue;
            }
            if b_gr[gr as usize] > MAX_BITS_PER_CHANNEL {
                ok = 0;
            } else {
                sc.est += c_gr[gr as usize].estbits as f64;
                sc.real += b_gr[gr as usize] as f64;
            }
            bits += b_gr[gr as usize];
            d += d_gr[gr as usize];
        }
    }
    *d_out = d;
    *ok_out = ok;
    bits
}

/// Port of `fq_extend()` (flame_quant.h:10020-10042): deepens
/// the tables of the frame so that they serve lambdas down to
/// `l2_floor`; returns 0 if no band table was truncated.
pub fn fq_extend(gfc: &LameInternalFlags, fp: &FlameParams, f: &mut FqFrame, l2_floor: f64) -> i32 {
    let cfg = &gfc.cfg;
    let mut any = 0;
    for gr in 0..cfg.mode_gr {
        for ch in 0..cfg.channels_out {
            let u = &f.units[(gr * 2 + ch) as usize];
            if u.active == 0 {
                continue;
            }
            for b in 0..u.nb {
                any |= u.trunc[b as usize] as i32;
            }
        }
    }
    if any == 0 {
        return 0;
    }
    f.l2_floor = l2_floor;
    let mode_ext = f.mode_ext;
    let FqFrame {
        tt, xrpow, units, ..
    } = f;
    for gr in 0..cfg.mode_gr {
        for ch in 0..cfg.channels_out {
            let uidx = (gr * 2 + ch) as usize;
            if units[uidx].active != 0 {
                fq_build(
                    gfc,
                    fp,
                    None,
                    &tt[gr as usize][ch as usize],
                    &[],
                    &xrpow[gr as usize][ch as usize],
                    &mut units[uidx],
                    2.0f64.powf(l2_floor) as f32,
                    1,
                    (ch == 1 && mode_ext == MpegChannelMode::MPG_MD_MS_LR as i32) as i32,
                    0.0f32,
                );
            }
        }
    }
    1
}

/// Port of `fq_proxy_unit()` (flame_quant.h:10044-10180, under
/// `#ifdef FQ_CHECK` in C): what the unit would cost at `lambda`
/// if every band could have the step that suits it best: no
/// scalefactors to pay for and no limits on them.
pub fn fq_proxy_unit(
    _fp: &FlameParams,
    u: &FqUnit,
    lambda: f32,
    bits_out: &mut f32,
    d_out: &mut f32,
) {
    let mut bits = 0.0f32;
    let mut d = 0.0f32;
    let lam_pen = if u.hcap_u > 0.0 && lambda > u.hcap_u {
        u.hcap_u
    } else {
        lambda
    };
    let dl = lambda - lam_pen;
    let fast_p = lam_pen == lambda;
    for b in 0..u.nb {
        let b = b as usize;
        let pz = u.pz[b];
        let cz = u.dz[b] + lam_pen * pz;
        let mut best = cz;
        let mut raw = [0.0f32; FQ_NS];
        let mut var = [0u8; FQ_NS];
        let mut kb = 0;
        let km = u.kmax[b];
        let hv = u.has_v[b];
        let has_p = pz > 0.0;
        let one_term = !has_p || fast_p;
        let d0 = &u.dist[0][b];
        if km <= 1 {
            d += u.dz[b];
            continue;
        }
        // Fast path 1: only variant 0 exists for this band.
        if hv == 0 {
            let f0 = &u.fb[0][b];
            let q0 = if has_p { &u.fbp[0][b] } else { f0 };
            for k in 1..km {
                let k = k as usize;
                let c = if one_term {
                    d0[k] + lambda * q0[k]
                } else {
                    d0[k] + dl * f0[k] + lam_pen * q0[k]
                };
                if c < best {
                    best = c;
                    kb = k as i32;
                }
            }
            if kb > 0 {
                bits += f0[kb as usize];
                d += d0[kb as usize];
            } else {
                d += u.dz[b];
            }
            continue;
        }
        // Fast path 2: two variants (v0 + v2 or v0 + v1).
        if hv == 4 || hv == 2 {
            let vx = if hv == 4 { 2 } else { 1 };
            let dx = &u.dist[vx][b];
            let f0 = &u.fb[0][b];
            let fx = &u.fb[vx][b];
            let q0 = if has_p { &u.fbp[0][b] } else { f0 };
            let qx = if has_p { &u.fbp[vx][b] } else { fx };
            let mut vb = 0;
            for k in 1..km {
                let k = k as usize;
                let mut c = if one_term {
                    d0[k] + lambda * q0[k]
                } else {
                    d0[k] + dl * f0[k] + lam_pen * q0[k]
                };
                let cx = if one_term {
                    dx[k] + lambda * qx[k]
                } else {
                    dx[k] + dl * fx[k] + lam_pen * qx[k]
                };
                let mut bv = 0;
                if cx < c {
                    c = cx;
                    bv = vx;
                }
                if c < best {
                    best = c;
                    kb = k as i32;
                    vb = bv;
                }
            }
            if kb > 0 {
                bits += u.fb[vb][b][kb as usize];
                d += u.dist[vb][b][kb as usize];
            } else {
                d += u.dz[b];
            }
            continue;
        }
        {
            let d1 = &u.dist[1][b];
            let d2 = &u.dist[2][b];
            let d3 = &u.dist[3][b];
            let has1 = (hv & 2) != 0;
            let has2 = (hv & 4) != 0;
            let has3 = (hv & 8) != 0;
            if one_term {
                let q0 = if has_p { &u.fbp[0][b] } else { &u.fb[0][b] };
                let q1 = if has_p { &u.fbp[1][b] } else { &u.fb[1][b] };
                let q2 = if has_p { &u.fbp[2][b] } else { &u.fb[2][b] };
                let q3 = if has_p { &u.fbp[3][b] } else { &u.fb[3][b] };
                for k in 1..km {
                    let k = k as usize;
                    let mut c = d0[k] + lambda * q0[k];
                    let mut bv = 0;
                    if has1 {
                        let c1 = d1[k] + lambda * q1[k];
                        if c1 < c {
                            c = c1;
                            bv = 1;
                        }
                    }
                    if has2 {
                        let c2 = d2[k] + lambda * q2[k];
                        if c2 < c {
                            c = c2;
                            bv = 2;
                        }
                    }
                    if has3 {
                        let c3 = d3[k] + lambda * q3[k];
                        if c3 < c {
                            c = c3;
                            bv = 3;
                        }
                    }
                    var[k] = bv as u8;
                    raw[k] = c;
                }
            } else {
                let f0 = &u.fb[0][b];
                let f1 = &u.fb[1][b];
                let f2 = &u.fb[2][b];
                let f3 = &u.fb[3][b];
                let q0 = &u.fbp[0][b];
                let q1 = &u.fbp[1][b];
                let q2 = &u.fbp[2][b];
                let q3 = &u.fbp[3][b];
                for k in 1..km {
                    let k = k as usize;
                    let mut c = d0[k] + dl * f0[k] + lam_pen * q0[k];
                    let mut bv = 0;
                    if has1 {
                        let c1 = d1[k] + dl * f1[k] + lam_pen * q1[k];
                        if c1 < c {
                            c = c1;
                            bv = 1;
                        }
                    }
                    if has2 {
                        let c2 = d2[k] + dl * f2[k] + lam_pen * q2[k];
                        if c2 < c {
                            c = c2;
                            bv = 2;
                        }
                    }
                    if has3 {
                        let c3 = d3[k] + dl * f3[k] + lam_pen * q3[k];
                        if c3 < c {
                            c = c3;
                            bv = 3;
                        }
                    }
                    var[k] = bv as u8;
                    raw[k] = c;
                }
            }
        }
        for k in 1..km {
            let k = k as usize;
            if raw[k] < best {
                best = raw[k];
                kb = k as i32;
            }
        }
        if kb > 0 {
            bits += u.fb[var[kb as usize] as usize][b][kb as usize];
            d += u.dist[var[kb as usize] as usize][b][kb as usize];
        } else {
            d += u.dz[b];
        }
    }
    *bits_out = bits;
    *d_out = d;
}

/// Port of `fq_proxy_frame()` (flame_quant.h:10182-10202, under
/// `#ifdef FQ_CHECK` in C): proxy bits/distortion of a whole
/// frame at `l2` = log2(lambda).
pub fn fq_proxy_frame(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    f: &FqFrame,
    l2: f64,
    bits_out: &mut f32,
    d_out: &mut f32,
) {
    let cfg = &gfc.cfg;
    let lambda = 2.0f64.powf(l2) as f32;
    let mut bits = 0.0f32;
    let mut d = 0.0f32;
    for gr in 0..cfg.mode_gr {
        for ch in 0..cfg.channels_out {
            let u = &f.units[(gr * 2 + ch) as usize];
            if u.active == 0 {
                continue;
            }
            let (mut b1, mut d1) = (0.0f32, 0.0f32);
            fq_proxy_unit(fp, u, lambda, &mut b1, &mut d1);
            bits += b1;
            d += d1;
        }
    }
    *bits_out = bits;
    *d_out = d;
}

/// Port of `fq_proxy_frame_batch()` (flame_quant.h:10204-10905),
/// scalar `#else` path (lines 10861-10902): proxy
/// bits/distortion of a frame at each of `lams[..nlam]`, written
/// to `bits_out[..nlam]` / `d_out[..nlam]`. The NEON paths and
/// the FQ_CHECK self-check are skipped (see module doc). Note
/// this scalar path, unlike `fq_proxy_unit`, scans every variant
/// and step and skips unavailable (`dist >= FQ_BIG`) entries.
pub fn fq_proxy_frame_batch(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    f: &FqFrame,
    lams: &[f32],
    nlam: i32,
    bits_out: &mut [f32],
    d_out: &mut [f32],
) {
    // Runtime SIMD dispatch (see simd_tier): identical FP order
    // and output, wider auto-vectorization of the table scans.
    #[cfg(target_arch = "x86_64")]
    match super::simd_tier() {
        // SAFETY: tier checked the required features.
        2 => unsafe {
            return fq_proxy_frame_batch_avx512(gfc, fp, f, lams, nlam, bits_out, d_out);
        },
        1 => unsafe {
            return fq_proxy_frame_batch_avx2(gfc, fp, f, lams, nlam, bits_out, d_out);
        },
        _ => {}
    }
    fq_proxy_frame_batch_impl(gfc, fp, f, lams, nlam, bits_out, d_out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn fq_proxy_frame_batch_avx2(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    f: &FqFrame,
    lams: &[f32],
    nlam: i32,
    bits_out: &mut [f32],
    d_out: &mut [f32],
) {
    fq_proxy_frame_batch_impl(gfc, fp, f, lams, nlam, bits_out, d_out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2")]
unsafe fn fq_proxy_frame_batch_avx512(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    f: &FqFrame,
    lams: &[f32],
    nlam: i32,
    bits_out: &mut [f32],
    d_out: &mut [f32],
) {
    fq_proxy_frame_batch_impl(gfc, fp, f, lams, nlam, bits_out, d_out)
}

#[inline(always)]
fn fq_proxy_frame_batch_impl(
    gfc: &LameInternalFlags,
    _fp: &FlameParams,
    f: &FqFrame,
    lams: &[f32],
    nlam: i32,
    bits_out: &mut [f32],
    d_out: &mut [f32],
) {
    let cfg = &gfc.cfg;
    for j in 0..nlam {
        let lam = lams[j as usize];
        let (mut tb, mut td) = (0.0f32, 0.0f32);
        for gr in 0..cfg.mode_gr {
            for ch in 0..cfg.channels_out {
                let u = &f.units[(gr * 2 + ch) as usize];
                let hcap = u.hcap_u;
                let lp = if hcap > 0.0 && lam > hcap { hcap } else { lam };
                if u.active == 0 {
                    continue;
                }
                for b in 0..u.nb {
                    let b = b as usize;
                    let km = u.kmax[b];
                    let hv = u.has_v[b];
                    let mut best = u.dz[b] + lp * u.pz[b];
                    let (mut bb, mut bd) = (0.0f32, u.dz[b]);
                    // Hoisted row slices + pz branch out of the k
                    // loop; same scan order and strict-< update.
                    let pz_b = u.pz[b];
                    for v in 0..FQ_NV {
                        if v > 0 && ((hv >> v) & 1) == 0 {
                            continue;
                        }
                        let dist_vb = &u.dist[v][b][1..km as usize];
                        let fb_vb = &u.fb[v][b][1..km as usize];
                        if pz_b > 0.0 {
                            let fbp_vb = &u.fbp[v][b][1..km as usize];
                            for ((&dist, &fb), &fbp) in dist_vb.iter().zip(fb_vb).zip(fbp_vb) {
                                if v > 0 && dist >= FQ_BIG {
                                    continue;
                                }
                                let c = dist + (lam - lp) * fb + lp * fbp;
                                if c < best {
                                    best = c;
                                    bb = fb;
                                    bd = dist;
                                }
                            }
                        } else {
                            for (&dist, &fb) in dist_vb.iter().zip(fb_vb) {
                                if v > 0 && dist >= FQ_BIG {
                                    continue;
                                }
                                let c = dist + lam * fb;
                                if c < best {
                                    best = c;
                                    bb = fb;
                                    bd = dist;
                                }
                            }
                        }
                    }
                    tb += bb;
                    td += bd;
                }
            }
        }
        bits_out[j as usize] = tb;
        d_out[j as usize] = td;
    }
}

/// Port of `fq_curve_l2()` (flame_quant.h:10907-10920): the
/// lambda (as log2) at which the curve of the frame has the
/// given bits, linearly interpolated between sampled points.
/// `l2` accumulators are `double` in C.
pub fn fq_curve_l2(f: &FqFrame, bits: i32) -> f64 {
    if bits >= f.pt_bits[0] {
        return f.pt_l2[0] as f64;
    }
    let mut j = 0;
    while j + 1 < f.npts {
        if bits >= f.pt_bits[(j + 1) as usize] {
            let t = (f.pt_bits[j as usize] - bits) as f64
                / (f.pt_bits[j as usize] - f.pt_bits[(j + 1) as usize]) as f64;
            return f.pt_l2[j as usize] as f64
                + t * (f.pt_l2[(j + 1) as usize] - f.pt_l2[j as usize]) as f64;
        }
        j += 1;
    }
    f.pt_l2[(f.npts - 1) as usize] as f64
}

/// Port of `fq_frame_points()` (flame_quant.h:10922-11268):
/// estimates the rate-distortion curve of a frame for the plan.
/// `l2c` is where the last frame used about its own bits; the
/// frame may be very different (after a pause, for example), so
/// the start is first moved to where the frame can be coded at
/// all. The samples go down to `maxbits`, or to where the tables
/// end if the frame is unlikely to get more bits than it has
/// there, and up to almost no bits; they are dense near the
/// start and sparse far from it. Also fills the interpolated
/// sub-points and the deduplicated reservoir-DP tables, and
/// writes the lambda at which the frame uses its own bits to
/// `l2_mean`. The A64 upward pre-batch is skipped (module doc),
/// so `up_pre` stays 0 and upward points are evaluated in the
/// sequential batch loop below, at the same lambdas.
#[allow(clippy::too_many_arguments)]
pub fn fq_frame_points(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    sc: &mut FqScratch,
    f: &mut FqFrame,
    l2c: f64,
    maxbits: i32,
    proxy_b_ratio: f32,
    proxy_d_ratio: f32,
    l2_mean: &mut f64,
) {
    // Runtime SIMD dispatch (see simd_tier).
    #[cfg(target_arch = "x86_64")]
    match super::simd_tier() {
        // SAFETY: tier checked the required features.
        2 => unsafe {
            return fq_frame_points_avx512(
                gfc,
                fp,
                sc,
                f,
                l2c,
                maxbits,
                proxy_b_ratio,
                proxy_d_ratio,
                l2_mean,
            );
        },
        1 => unsafe {
            return fq_frame_points_avx2(
                gfc,
                fp,
                sc,
                f,
                l2c,
                maxbits,
                proxy_b_ratio,
                proxy_d_ratio,
                l2_mean,
            );
        },
        _ => {}
    }
    fq_frame_points_impl(
        gfc,
        fp,
        sc,
        f,
        l2c,
        maxbits,
        proxy_b_ratio,
        proxy_d_ratio,
        l2_mean,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn fq_frame_points_avx2(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    sc: &mut FqScratch,
    f: &mut FqFrame,
    l2c: f64,
    maxbits: i32,
    proxy_b_ratio: f32,
    proxy_d_ratio: f32,
    l2_mean: &mut f64,
) {
    fq_frame_points_impl(
        gfc,
        fp,
        sc,
        f,
        l2c,
        maxbits,
        proxy_b_ratio,
        proxy_d_ratio,
        l2_mean,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fq_frame_points_avx512(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    sc: &mut FqScratch,
    f: &mut FqFrame,
    l2c: f64,
    maxbits: i32,
    proxy_b_ratio: f32,
    proxy_d_ratio: f32,
    l2_mean: &mut f64,
) {
    fq_frame_points_impl(
        gfc,
        fp,
        sc,
        f,
        l2c,
        maxbits,
        proxy_b_ratio,
        proxy_d_ratio,
        l2_mean,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fq_frame_points_impl(
    gfc: &LameInternalFlags,
    fp: &FlameParams,
    _sc: &mut FqScratch,
    f: &mut FqFrame,
    l2c: f64,
    maxbits: i32,
    proxy_b_ratio: f32,
    proxy_d_ratio: f32,
    l2_mean: &mut f64,
) {
    let mut tl2 = [0.0f32; FQ_PTS];
    let mut td = [0.0f32; FQ_PTS];
    let mut tb = [0; FQ_PTS];
    let mut n = 0;
    let mut i;
    let mut nd;
    let half = (FQ_PTS / 2 - 1) as i32;
    let lowbits = f.mean_bits / 10;
    let topbits = 1.50f32;
    let mut dl2 = [0.0f32; FQ_PTS];
    let mut dd = [0.0f32; FQ_PTS];
    let mut db = [0; FQ_PTS];
    let mut l2;
    let mut start = l2c;
    let (rb, rd) = (proxy_b_ratio, proxy_d_ratio);
    let (mut pb, mut pd) = (0.0f32, 0.0f32);
    let mut b: i32;
    let mut d: f32;

    // Fast path: batch start + up to 7 downward lambdas in one
    // pass (C also pre-batches upward lambdas on A64; skipped).
    let up_pre = 0;
    let up_i_next = 0;
    let up_l2_next = start + fp.ptstep as f64;
    let up_l2_buf = [0.0f64; 8];
    let up_bp_buf = [0.0f32; 8];
    let up_bd_buf = [0.0f32; 8];
    {
        let mut blams = [0.0f32; 16];
        let mut bp = [0.0f32; 16];
        let mut bd = [0.0f32; 16];
        let mut bl2_v = [0.0f64; 16];
        let mut n_dn = 1;
        bl2_v[0] = start;
        blams[0] = 2.0f64.powf(start) as f32;
        l2 = start - fp.ptstep as f64;
        i = 1;
        while n_dn < 8
            && i < half
            && l2 >= start - ((half - 1) as f32 * fp.ptstep) as f64 - 1e-9
            && l2 >= f.l2_floor
        {
            bl2_v[n_dn as usize] = l2;
            blams[n_dn as usize] = 2.0f64.powf(l2) as f32;
            n_dn += 1;
            i += 1;
            l2 -= (fp.ptstep
                * if i > FQ_DENSE as i32 {
                    FQ_SPARSE as f32
                } else {
                    1.0
                }) as f64;
        }
        let nb = n_dn;
        fq_proxy_frame_batch(gfc, fp, f, &blams, nb, &mut bp, &mut bd);
        b = (bp[0] * rb + 0.5f32) as i32;
        d = bd[0] * rd;
        if b <= maxbits && (b > 0 || d <= 0.0) {
            dl2[0] = start as f32;
            db[0] = b;
            dd[0] = d;
            nd = 1;
            if b > 0 && b < maxbits {
                for bi in 1..n_dn {
                    b = (bp[bi as usize] * rb) as i32;
                    d = bd[bi as usize] * rd;
                    dl2[nd as usize] = bl2_v[bi as usize] as f32;
                    db[nd as usize] = b;
                    dd[nd as usize] = d;
                    nd += 1;
                    if b >= maxbits || b <= 0 {
                        break;
                    }
                }
            }
            // C copies the pre-batched upward points here;
            // up_pre is 0 on the scalar path.
        } else {
            // Rare case: start exceeded maxbits or coded to 0
            // bits on audible frame; adjust start.
            if b > maxbits {
                while b > maxbits && start < 40.0 {
                    start += if b > 2 * maxbits { 4.0 } else { 1.0 };
                    let lam_s = 2.0f64.powf(start) as f32;
                    fq_proxy_frame_batch(
                        gfc,
                        fp,
                        f,
                        &[lam_s],
                        1,
                        std::slice::from_mut(&mut pb),
                        std::slice::from_mut(&mut pd),
                    );
                    b = (pb * rb + 0.5f32) as i32;
                    d = pd * rd;
                }
            } else if b == 0 && d > 0.0 {
                let mut lo_start = start;
                while lo_start > -24.0 && b == 0 {
                    lo_start -= 4.0;
                    if lo_start < f.l2_floor {
                        fq_extend(gfc, fp, f, Min(lo_start, f.l2_floor - FQ_DEEPER));
                    }
                    let lam_s = 2.0f64.powf(lo_start) as f32;
                    fq_proxy_frame_batch(
                        gfc,
                        fp,
                        f,
                        &[lam_s],
                        1,
                        std::slice::from_mut(&mut pb),
                        std::slice::from_mut(&mut pd),
                    );
                    b = (pb * rb + 0.5f32) as i32;
                    d = pd * rd;
                    if b > maxbits {
                        let (mut a, mut c) = (lo_start, lo_start + 4.0);
                        lo_start = c;
                        for _ in 0..4 {
                            let m = 0.5 * (a + c);
                            let lam_m = 2.0f64.powf(m) as f32;
                            fq_proxy_frame_batch(
                                gfc,
                                fp,
                                f,
                                &[lam_m],
                                1,
                                std::slice::from_mut(&mut pb),
                                std::slice::from_mut(&mut pd),
                            );
                            let bm = (pb * rb + 0.5f32) as i32;
                            if bm <= maxbits && bm > 0 {
                                lo_start = m;
                                c = m;
                            } else if bm > maxbits {
                                a = m;
                            } else {
                                c = m;
                            }
                        }
                        let lam_s = 2.0f64.powf(lo_start) as f32;
                        fq_proxy_frame_batch(
                            gfc,
                            fp,
                            f,
                            &[lam_s],
                            1,
                            std::slice::from_mut(&mut pb),
                            std::slice::from_mut(&mut pd),
                        );
                        b = (pb * rb + 0.5f32) as i32;
                        d = pd * rd;
                        break;
                    }
                }
                start = lo_start;
            }
            dl2[0] = start as f32;
            db[0] = b;
            dd[0] = d;
            nd = 1;
            l2 = start - fp.ptstep as f64;
            i = 1;
        }
    }
    // Remaining downwards in lambda: more bits (8-lambda batches).
    while nd > 0
        && i < half
        && b < maxbits
        && b > 0
        && l2 >= start - ((half - 1) as f32 * fp.ptstep) as f64 - 1e-9
    {
        let mut blams = [0.0f32; 8];
        let mut bp = [0.0f32; 8];
        let mut bd = [0.0f32; 8];
        let mut bl2_v = [0.0f64; 8];
        let mut nb = 0;
        if l2 < f.l2_floor
            && (b >= maxbits
                || (b as f32) >= topbits * f.mean_bits as f32
                || fq_extend(gfc, fp, f, Min(l2, f.l2_floor - FQ_DEEPER)) == 0)
        {
            break;
        }
        while nb < 8
            && i < half
            && l2 >= start - ((half - 1) as f32 * fp.ptstep) as f64 - 1e-9
            && l2 >= f.l2_floor
        {
            bl2_v[nb as usize] = l2;
            blams[nb as usize] = 2.0f64.powf(l2) as f32;
            nb += 1;
            i += 1;
            l2 -= (fp.ptstep
                * if i > FQ_DENSE as i32 {
                    FQ_SPARSE as f32
                } else {
                    1.0
                }) as f64;
        }
        if nb == 0 {
            break;
        }
        fq_proxy_frame_batch(gfc, fp, f, &blams, nb, &mut bp, &mut bd);
        for bi in 0..nb {
            b = (bp[bi as usize] * rb) as i32;
            d = bd[bi as usize] * rd;
            dl2[nd as usize] = bl2_v[bi as usize] as f32;
            db[nd as usize] = b;
            dd[nd as usize] = d;
            nd += 1;
            if b >= maxbits || b <= 0 {
                break;
            }
        }
    }
    for i2 in (0..nd).rev() {
        tl2[n as usize] = dl2[i2 as usize];
        tb[n as usize] = db[i2 as usize];
        td[n as usize] = dd[i2 as usize];
        n += 1;
    }
    // Upwards: fewer bits (pre-batched points first on A64 —
    // none here — then 8-lambda batches).
    b = if nd > 0 { db[0] } else { maxbits };
    l2 = start + fp.ptstep as f64;
    i = 0;
    if up_pre > 0 && b > lowbits {
        for bi in 0..up_pre {
            b = (up_bp_buf[bi as usize] * rb) as i32;
            d = up_bd_buf[bi as usize] * rd;
            tl2[n as usize] = up_l2_buf[bi as usize] as f32;
            tb[n as usize] = b;
            td[n as usize] = d;
            n += 1;
            if b <= lowbits {
                break;
            }
        }
        i = up_i_next;
        l2 = up_l2_next;
    }
    while i < half && b > lowbits && l2 <= start + (half as f32 * fp.ptstep) as f64 + 1e-9 {
        let mut blams = [0.0f32; 8];
        let mut bp = [0.0f32; 8];
        let mut bd = [0.0f32; 8];
        let mut bl2_v = [0.0f64; 8];
        let mut nb = 0;
        while nb < 8 && i < half && l2 <= start + (half as f32 * fp.ptstep) as f64 + 1e-9 {
            bl2_v[nb as usize] = l2;
            blams[nb as usize] = 2.0f64.powf(l2) as f32;
            nb += 1;
            i += 1;
            l2 += (fp.ptstep
                * if i >= FQ_DENSE as i32 {
                    FQ_SPARSE as f32
                } else {
                    1.0
                }) as f64;
        }
        fq_proxy_frame_batch(gfc, fp, f, &blams, nb, &mut bp, &mut bd);
        for bi in 0..nb {
            b = (bp[bi as usize] * rb) as i32;
            d = bd[bi as usize] * rd;
            tl2[n as usize] = bl2_v[bi as usize] as f32;
            tb[n as usize] = b;
            td[n as usize] = d;
            n += 1;
            if b <= lowbits {
                break;
            }
        }
    }
    // Keep the points on which bits strictly descend and D ascends.
    f.npts = 0;
    for i in 0..n {
        let j = f.npts;
        if j > 0
            && (tb[i as usize] >= f.pt_bits[(j - 1) as usize]
                || td[i as usize] <= f.pt_D[(j - 1) as usize])
        {
            continue;
        }
        f.pt_l2[j as usize] = tl2[i as usize];
        f.pt_bits[j as usize] = tb[i as usize];
        f.pt_D[j as usize] = td[i as usize];
        f.npts += 1;
    }
    if f.npts == 0 {
        // No sample could be coded; the solver searches the
        // whole range.
        f.pt_l2[0] = 40.0;
        f.pt_bits[0] = 0;
        f.pt_D[0] = 0.0;
        f.npts = 1;
        f.unsampled = 1;
    } else {
        f.unsampled = 0;
    }
    // Between two points the bits are taken as linear and the
    // distortion as geometric (it falls by about the same factor
    // for every bit added), which lets the points be far apart.
    f.nsub = 0;
    for i in 0..f.npts {
        let sub = if i + 1 < f.npts { FQ_SUB as i32 } else { 1 };
        for k in 0..sub {
            let mut sb = f.pt_bits[i as usize];
            let mut sd = f.pt_D[i as usize];
            if k != 0 {
                let t = k as f32 / sub as f32;
                sb += (t * (f.pt_bits[(i + 1) as usize] - f.pt_bits[i as usize]) as f32) as i32;
                if sd > 0.0 && f.pt_D[(i + 1) as usize] > 0.0 {
                    sd = if sub == 2 {
                        (sd * f.pt_D[(i + 1) as usize]).sqrt()
                    } else {
                        sd * (f.pt_D[(i + 1) as usize] / sd).powf(t)
                    };
                } else {
                    sd += t * (f.pt_D[(i + 1) as usize] - sd);
                }
            }
            f.sub_bits[f.nsub as usize] = sb;
            f.sub_D[f.nsub as usize] = sd;
            f.nsub += 1;
        }
    }
    // Precompute deduplicated reservoir-DP shift/D tables once
    // per frame for all 4 grids.
    f.dp_R = -1;
    if f.resv_max_f >= 8 {
        fq_build_dp_tables(f, f.resv_max_f / 8);
    }
    // The lambda at which the frame uses its own bits. A frame
    // that needs fewer bits than that everywhere (near silence)
    // says nothing about it.
    *l2_mean = l2c;
    if f.pt_bits[0] > f.mean_bits {
        for i in 0..f.npts {
            if f.pt_bits[i as usize] <= f.mean_bits {
                *l2_mean = f.pt_l2[i as usize] as f64;
                break;
            }
            *l2_mean = (f.pt_l2[i as usize] + fp.ptstep) as f64;
        }
    } else if f.npts > 1
        && (f.pt_l2[0] as f64) < l2c - 1.0
        && f.pt_bits[0] > f.mean_bits / 4
        && f.pt_bits[0] > f.pt_bits[1] + f.pt_bits[1] / 16
    {
        // The samples end before the frame uses its own bits,
        // and it was still gaining there: this is not near
        // silence, the bitrate is high for the material. The
        // next frame looks further down.
        *l2_mean = f.pt_l2[0] as f64;
    }
}

/// Port of `fq_build_dp_tables()` (flame_quant.h:11270-11336):
/// deduplicated reservoir-DP shift/D tables for the 16/8/4/2-byte
/// grids, from the frame's sampled points (`pt_*`, 16/8/4-byte)
/// and interpolated sub-points (`sub_*`, 2-byte). `r` is the
/// reservoir capacity in bytes; shifts are reservoir change in
/// grid units, clamped to one past the grid, and consecutive
/// points with the same shift keep the smaller distortion. (The
/// same code is inlined in C `fq_frame_points`; here that call
/// site uses this function — identical arithmetic.)
pub fn fq_build_dp_tables(f: &mut FqFrame, r: i32) {
    let r2 = r / 2;
    let r4 = r2 / 2;
    let r8 = r4 / 2;
    let r16 = r8 / 2;
    let (mut np16, mut np8, mut np4, mut np2) = (0, 0, 0, 0);
    for j in 0..f.npts {
        let bits = f.pt_bits[j as usize];
        let dj = f.pt_D[j as usize];
        let diff = f.mean_bits - bits;
        let mut s16 = if diff >= 0 {
            diff >> 7
        } else {
            -((-diff + 127) >> 7)
        };
        let mut s8 = if diff >= 0 {
            diff >> 6
        } else {
            -((-diff + 63) >> 6)
        };
        let mut s4 = if diff >= 0 {
            diff >> 5
        } else {
            -((-diff + 31) >> 5)
        };
        if s16 > r16 + 1 {
            s16 = r16 + 1;
        }
        if s16 < -(r16 + 1) {
            s16 = -(r16 + 1);
        }
        if np16 > 0 && f.p16_shift[(np16 - 1) as usize] == s16 as i16 {
            if dj < f.p16_D[(np16 - 1) as usize] {
                f.p16_D[(np16 - 1) as usize] = dj;
            }
        } else {
            f.p16_shift[np16 as usize] = s16 as i16;
            f.p16_D[np16 as usize] = dj;
            np16 += 1;
        }
        if s8 > r8 + 1 {
            s8 = r8 + 1;
        }
        if s8 < -(r8 + 1) {
            s8 = -(r8 + 1);
        }
        if np8 > 0 && f.p8_shift[(np8 - 1) as usize] == s8 as i16 {
            if dj < f.p8_D[(np8 - 1) as usize] {
                f.p8_D[(np8 - 1) as usize] = dj;
            }
        } else {
            f.p8_shift[np8 as usize] = s8 as i16;
            f.p8_D[np8 as usize] = dj;
            np8 += 1;
        }
        if s4 > r4 + 1 {
            s4 = r4 + 1;
        }
        if s4 < -(r4 + 1) {
            s4 = -(r4 + 1);
        }
        if np4 > 0 && f.p4_shift[(np4 - 1) as usize] == s4 as i16 {
            if dj < f.p4_D[(np4 - 1) as usize] {
                f.p4_D[(np4 - 1) as usize] = dj;
            }
        } else {
            f.p4_shift[np4 as usize] = s4 as i16;
            f.p4_D[np4 as usize] = dj;
            np4 += 1;
        }
    }
    for j in 0..f.nsub {
        let bits = f.sub_bits[j as usize];
        let dj = f.sub_D[j as usize];
        let diff = f.mean_bits - bits;
        let mut s2 = if diff >= 0 {
            diff >> 4
        } else {
            -((-diff + 15) >> 4)
        };
        if s2 > r2 + 1 {
            s2 = r2 + 1;
        }
        if s2 < -(r2 + 1) {
            s2 = -(r2 + 1);
        }
        if np2 > 0 && f.p2_shift[(np2 - 1) as usize] == s2 as i16 {
            if dj < f.p2_D[(np2 - 1) as usize] {
                f.p2_D[(np2 - 1) as usize] = dj;
            }
        } else {
            f.p2_shift[np2 as usize] = s2 as i16;
            f.p2_D[np2 as usize] = dj;
            np2 += 1;
        }
    }
    f.np16 = np16;
    f.np8 = np8;
    f.np4 = np4;
    f.np2 = np2;
    f.dp_R = r;
}

/// Port of `fq_dp_step()` (flame_quant.h:11338-11419), scalar
/// `#else` path: one min-plus DP step,
/// `vc[r] = min_j (pD[j] + vp[r + pshift[j]])` for
/// `r in 0..=r_lim`, skipping infeasible `r < -pshift[j]`.
/// C `vp` points into the padded `Vp` array so negative shifts
/// are in bounds; here `vp_base` is that pointer's offset into
/// the `vp` slice. `rcap` is unused in C too.
#[allow(clippy::too_many_arguments)]
pub fn fq_dp_step(
    vp: &[f32],
    vp_base: usize,
    rcap: i32,
    pshift: &[i16],
    pd: &[f32],
    np: i32,
    r_lim: i32,
    vc: &mut [f32],
) {
    // Runtime SIMD dispatch (see simd_tier): the min-plus inner
    // loop auto-vectorizes; min/add order per element is exact.
    #[cfg(target_arch = "x86_64")]
    match super::simd_tier() {
        // SAFETY: tier checked the required features.
        2 => unsafe {
            return fq_dp_step_avx512(vp, vp_base, rcap, pshift, pd, np, r_lim, vc);
        },
        1 => unsafe {
            return fq_dp_step_avx2(vp, vp_base, rcap, pshift, pd, np, r_lim, vc);
        },
        _ => {}
    }
    fq_dp_step_impl(vp, vp_base, rcap, pshift, pd, np, r_lim, vc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn fq_dp_step_avx2(
    vp: &[f32],
    vp_base: usize,
    rcap: i32,
    pshift: &[i16],
    pd: &[f32],
    np: i32,
    r_lim: i32,
    vc: &mut [f32],
) {
    fq_dp_step_impl(vp, vp_base, rcap, pshift, pd, np, r_lim, vc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fq_dp_step_avx512(
    vp: &[f32],
    vp_base: usize,
    rcap: i32,
    pshift: &[i16],
    pd: &[f32],
    np: i32,
    r_lim: i32,
    vc: &mut [f32],
) {
    fq_dp_step_impl(vp, vp_base, rcap, pshift, pd, np, r_lim, vc)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fq_dp_step_impl(
    vp: &[f32],
    vp_base: usize,
    _rcap: i32,
    pshift: &[i16],
    pd: &[f32],
    np: i32,
    r_lim: i32,
    vc: &mut [f32],
) {
    vc[..=(r_lim as usize)].fill(FQ_BIG);
    for j in 0..np {
        let s0 = pshift[j as usize] as i32;
        let r_lo = if s0 < 0 { -s0 } else { 0 };
        let d0 = pd[j as usize];
        let src_lo = (vp_base as i32 + r_lo + s0) as usize;
        let src = &vp[src_lo..src_lo + (r_lim - r_lo + 1) as usize];
        let dst = &mut vc[(r_lo as usize)..=(r_lim as usize)];
        for (dst_r, &src_r) in dst.iter_mut().zip(src) {
            let v0 = d0 + src_r;
            if v0 < *dst_r {
                *dst_r = v0;
            }
        }
    }
}

/// Port of `fq_vp_fill()` (flame_quant.h:11421-11444), scalar
/// path: copies `vn[0..=rcap]` to `vp[vp_base..]` and pads above
/// with `vn[rcap]` (reservoir full) up to `2 * r_lim + 1`, so DP
/// shifts past the cap read the capped value.
pub fn fq_vp_fill(vp: &mut [f32], vp_base: usize, vn: &[f32], rcap: i32, r_lim: i32) {
    let vcap = vn[rcap as usize];
    let hi = 2 * r_lim + 1;
    vp[vp_base..vp_base + (rcap + 1) as usize].copy_from_slice(&vn[..(rcap + 1) as usize]);
    for r in rcap + 1..=hi {
        vp[vp_base + r as usize] = vcap;
    }
}

/// One tier of the `fq_plan` DP loop (flame_quant.h:11507-11624
/// repeats this body per grid): step frame `i` at grid unit
/// `unit_bits` bits / reservoir limit `r_lim`, repairing
/// infeasible low-reservoir states with a linear penalty, then
/// swap Vn/Vc. `vn`/`vc` are the ping-pong rows (local copies of
/// `st.V` rows; see `fq_plan`).
#[allow(clippy::too_many_arguments)]
fn fq_plan_tier(
    st: &mut FqState,
    i: i32,
    unit_bits: i32,
    r_lim: i32,
    r_big: i32,
    vp_base: usize,
    vn: &mut [f32; 512],
    vc: &mut [f32; 512],
) {
    let cap = st.cap;
    let head = st.head;
    let reset_frame = st.p.reset_frame;
    let nout = st.nout;
    let rcap = if reset_frame > 0 && nout + i as i64 == reset_frame as i64 - 1 {
        0
    } else {
        r_lim
    };
    let fidx = ((head + i) % cap) as usize;
    if st.q[fidx].dp_R != r_big {
        fq_build_dp_tables(&mut st.q[fidx], r_big);
    }
    fq_vp_fill(&mut st.Vp, vp_base, vn, rcap, r_lim);
    // Select this tier's shift/D table by grid unit.
    let (pshift, pd, np): (&[i16], &[f32], i32) = match unit_bits {
        128 => (&st.q[fidx].p16_shift, &st.q[fidx].p16_D, st.q[fidx].np16),
        64 => (&st.q[fidx].p8_shift, &st.q[fidx].p8_D, st.q[fidx].np8),
        32 => (&st.q[fidx].p4_shift, &st.q[fidx].p4_D, st.q[fidx].np4),
        _ => (&st.q[fidx].p2_shift, &st.q[fidx].p2_D, st.q[fidx].np2),
    };
    fq_dp_step(&st.Vp, vp_base, rcap, pshift, pd, np, r_lim, vc);
    if vc[0] >= FQ_BIG {
        let f = &st.q[fidx];
        let d = f.pt_D[(f.npts - 1) as usize];
        let need = f.pt_bits[(f.npts - 1) as usize];
        let inv_n = 4.0f32 / Max(need, 1) as f32;
        let mut r = 0;
        while r <= r_lim && vc[r as usize] >= FQ_BIG {
            let avail = f.mean_bits + unit_bits * r;
            vc[r as usize] = d * (1.0f32 + (need - avail) as f32 * inv_n) + vn[0];
            r += 1;
        }
    }
    std::mem::swap(vn, vc);
}

/// Grid expansion of `fq_plan` (flame_quant.h:11527-11541 and
/// repeats): interpolate Vn on the coarser grid to Vc on the
/// twice-finer grid `0..=r_fine` (coarse limit `r_coarse`),
/// extrapolating past the coarse end, then swap Vn/Vc.
fn fq_plan_expand(vn: &mut [f32; 512], vc: &mut [f32; 512], r_fine: i32, r_coarse: i32) {
    for r in 0..=r_fine {
        let k = r >> 1;
        if (r & 1) == 0 {
            vc[r as usize] = if k <= r_coarse {
                vn[k as usize]
            } else {
                vn[r_coarse as usize]
                    + (k - r_coarse) as f32 * (vn[r_coarse as usize] - vn[(r_coarse - 1) as usize])
            };
        } else if k < r_coarse {
            vc[r as usize] = 0.5f32 * (vn[k as usize] + vn[(k + 1) as usize]);
        } else {
            vc[r as usize] = vn[r_coarse as usize]
                + 0.5f32 * (vn[r_coarse as usize] - vn[(r_coarse - 1) as usize]);
        }
    }
    std::mem::swap(vn, vc);
}

/// Port of `fq_plan()` (flame_quant.h:11446-11687): plans the
/// reservoir over the queued frames; returns the bits the first
/// frame may use. Sets `st.Vfut` (row index into `st.V`),
/// `st.r0` and `st.rcap0` for the solver. C ping-pongs pointers
/// into `st.V[0]`/`st.V[1]`; here the rows are local copies,
/// swapped the same way, and the final Vc row is written back
/// to `st.V[vc_row]` with `st.Vfut = vc_row`.
pub fn fq_plan(st: &mut FqState, resv_bits: i32, resv_max: i32) -> i32 {
    let r_big = resv_max / 8;
    let r2 = r_big / 2;
    let r4 = r2 / 2;
    let r8 = r4 / 2;
    let r16 = r8 / 2;
    let mut n = st.count;
    while n > 1 && st.q[((st.head + n - 1) % st.cap) as usize].built == 0 {
        n -= 1;
    }
    let lam_end = 2.0f64.powf(st.l2_last) as f32 * st.p.endval;
    let mut vn = st.V[0];
    let mut vc = st.V[1];
    let (mut vn_row, mut vc_row) = (0usize, 1usize);
    let vp_base = (r_big + 1) as usize;
    let r0 = Min(resv_bits, resv_max) / 8;
    let use_r4 = r4 >= 16 && n > 5;
    let use_r8 = use_r4 && r8 >= 16 && n > 10;
    let use_r16 = use_r8 && r16 >= 16 && n > 18;
    let i_split = if use_r4 { 3 } else { n - 1 };
    let i_split8 = if use_r8 { 8 } else { n - 1 };
    let i_split16 = if use_r16 { 16 } else { n - 1 };

    // Fill negative-reservoir sentinel padding ONCE for all
    // frames and tiers.
    {
        let neg_n = r2 + 2;
        for r in -neg_n..0 {
            st.Vp[(vp_base as i32 + r) as usize] = FQ_BIG;
        }
    }

    // 4-tier reservoir DP with precomputed per-frame shift/D
    // tables:
    // - Far frames i = n-1..17:   16-byte (128-bit) grid (R16 states)
    // - Distant frames i = 16..9:  8-byte (64-bit)  grid (R8 states)
    // - Medium frames i = 8..4:    4-byte (32-bit)  grid (R4 states)
    // - Near frames i = 3..1:      2-byte (16-bit)  grid (R2 states)
    // - Frame 0:                   1-byte (8-bit)   resolution (R states)
    if use_r4 {
        if use_r8 {
            if use_r16 {
                for r in 0..=r16 {
                    vn[r as usize] = -lam_end * 128.0f32 * r as f32;
                }
                let mut i = n - 1;
                while i > i_split16 {
                    fq_plan_tier(st, i, 128, r16, r_big, vp_base, &mut vn, &mut vc);
                    std::mem::swap(&mut vn_row, &mut vc_row);
                    i -= 1;
                }
                // Expand 16-byte Vn[0..R16] to 8-byte Vc[0..R8].
                fq_plan_expand(&mut vn, &mut vc, r8, r16);
                std::mem::swap(&mut vn_row, &mut vc_row);
            } else {
                for r in 0..=r8 {
                    vn[r as usize] = -lam_end * 64.0f32 * r as f32;
                }
            }
            let mut i = i_split16;
            while i > i_split8 {
                fq_plan_tier(st, i, 64, r8, r_big, vp_base, &mut vn, &mut vc);
                std::mem::swap(&mut vn_row, &mut vc_row);
                i -= 1;
            }
            // Expand 8-byte Vn[0..R8] to 4-byte Vc[0..R4].
            fq_plan_expand(&mut vn, &mut vc, r4, r8);
            std::mem::swap(&mut vn_row, &mut vc_row);
        } else {
            for r in 0..=r4 {
                vn[r as usize] = -lam_end * 32.0f32 * r as f32;
            }
        }
        let mut i = i_split8;
        while i > i_split {
            fq_plan_tier(st, i, 32, r4, r_big, vp_base, &mut vn, &mut vc);
            std::mem::swap(&mut vn_row, &mut vc_row);
            i -= 1;
        }
        // Expand 4-byte Vn[0..R4] to 2-byte Vc[0..R2].
        fq_plan_expand(&mut vn, &mut vc, r2, r4);
        std::mem::swap(&mut vn_row, &mut vc_row);
    } else {
        for r in 0..=r2 {
            vn[r as usize] = -lam_end * 16.0f32 * r as f32;
        }
    }
    let mut i = i_split;
    while i >= 1 {
        fq_plan_tier(st, i, 16, r2, r_big, vp_base, &mut vn, &mut vc);
        std::mem::swap(&mut vn_row, &mut vc_row);
        i -= 1;
    }
    // Expand 2-byte Vn[0..R2] to 1-byte Vc[0..R] for frame 0.
    // (Not fq_plan_expand: the even case has no extrapolation
    // branch and R2 == 0 is guarded.)
    for r in 0..=r_big {
        let k = r >> 1;
        if (r & 1) == 0 {
            vc[r as usize] = vn[k as usize];
        } else if k < r2 {
            vc[r as usize] = 0.5f32 * (vn[k as usize] + vn[(k + 1) as usize]);
        } else {
            vc[r as usize] = if r2 > 0 {
                vn[r2 as usize] + 0.5f32 * (vn[r2 as usize] - vn[(r2 - 1) as usize])
            } else {
                vn[0]
            };
        }
    }
    let budget;
    {
        let fidx = (st.head % st.cap) as usize;
        let rcap = if st.p.reset_frame > 0 && st.nout == st.p.reset_frame as i64 - 1 {
            0
        } else {
            r_big
        };
        let mut bestr = 0;
        let mut bestv = FQ_BIG;
        st.V[vc_row] = vc;
        st.Vfut = vc_row;
        st.r0 = r0;
        st.rcap0 = rcap;
        let f = &st.q[fidx];
        for j in 0..f.nsub {
            let bits = f.sub_bits[j as usize];
            let d = f.sub_D[j as usize];
            let shift = if f.mean_bits >= bits {
                (f.mean_bits - bits) / 8
            } else {
                -((bits - f.mean_bits + 7) / 8)
            };
            let nr = r0 + shift;
            if nr >= 0 {
                let rr = if nr > rcap { rcap } else { nr };
                let v = d + vc[rr as usize];
                if v < bestv {
                    bestv = v;
                    bestr = rr;
                }
            }
        }
        if bestv >= FQ_BIG {
            bestr = 0;
        }
        budget = f.mean_bits + 8 * r0 - 8 * bestr;
    }
    budget
}

#[cfg(test)]
mod tests {
    use super::*;

    // FqFrame is ~550 KB; constructing one needs more than the
    // default 2 MB test-thread stack.
    fn big_stack(body: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(body)
            .unwrap()
            .join()
            .unwrap();
    }

    fn frame_with_curve() -> Box<FqFrame> {
        let mut f = Box::<FqFrame>::default();
        f.mean_bits = 1000;
        f.npts = 3;
        f.pt_l2[0] = 0.0;
        f.pt_l2[1] = 1.0;
        f.pt_l2[2] = 2.0;
        f.pt_bits[0] = 1600;
        f.pt_bits[1] = 1000;
        f.pt_bits[2] = 400;
        f.pt_D[0] = 1.0;
        f.pt_D[1] = 2.0;
        f.pt_D[2] = 4.0;
        f.nsub = 3;
        f.sub_bits[0] = 1600;
        f.sub_bits[1] = 1000;
        f.sub_bits[2] = 400;
        f.sub_D[0] = 1.0;
        f.sub_D[1] = 2.0;
        f.sub_D[2] = 4.0;
        f.built = 1;
        f.dp_R = -1;
        f
    }

    #[test]
    fn fq_curve_l2_interpolates_and_clamps() {
        big_stack(fq_curve_l2_interpolates_and_clamps_body);
    }

    fn fq_curve_l2_interpolates_and_clamps_body() {
        let f = frame_with_curve();
        assert_eq!(fq_curve_l2(&f, 2000), 0.0);
        assert_eq!(fq_curve_l2(&f, 1600), 0.0);
        assert_eq!(fq_curve_l2(&f, 1000), 1.0);
        // Halfway in bits between points 0 and 1.
        assert_eq!(fq_curve_l2(&f, 1300), 0.5);
        assert_eq!(fq_curve_l2(&f, 400), 2.0);
        assert_eq!(fq_curve_l2(&f, 0), 2.0);
    }

    #[test]
    fn fq_dp_step_min_plus_with_negative_shift() {
        big_stack(fq_dp_step_min_plus_with_negative_shift_body);
    }

    fn fq_dp_step_min_plus_with_negative_shift_body() {
        // vp base at index 2: vp[r] for r in -2..=4.
        let vp = [FQ_BIG, FQ_BIG, 10.0, 9.0, 8.0, 7.0, 6.0];
        let pshift = [0i16, -1, 2];
        let pd = [1.0f32, 0.5, 3.0];
        let mut vc = [0.0f32; 5];
        fq_dp_step(&vp, 2, 4, &pshift, &pd, 3, 2, &mut vc);
        // r=0: min(1+10, skip, 3+8)=11; r=1: min(1+9,.5+10,3+7)=10
        // r=2: min(1+8,.5+9,3+6)=9.
        assert_eq!(&vc[..3], &[11.0, 10.0, 9.0]);
    }

    #[test]
    fn fq_vp_fill_pads_with_cap() {
        big_stack(fq_vp_fill_pads_with_cap_body);
    }

    fn fq_vp_fill_pads_with_cap_body() {
        let vn = [5.0f32, 4.0, 3.0];
        let mut vp = [0.0f32; 16];
        fq_vp_fill(&mut vp, 2, &vn, 2, 4);
        assert_eq!(&vp[2..11], &[5.0, 4.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]);
    }

    #[test]
    fn fq_build_dp_tables_shifts_and_dedup() {
        big_stack(fq_build_dp_tables_shifts_and_dedup_body);
    }

    fn fq_build_dp_tables_shifts_and_dedup_body() {
        let mut f = frame_with_curve();
        fq_build_dp_tables(&mut f, 64);
        assert_eq!(f.dp_R, 64);
        // diffs 1000-1600=-600, 0, 600.
        // 2-byte grid: shifts -38->clamp -(32+1), 0, 37->33.
        assert_eq!(f.np2, 3);
        assert_eq!(f.p2_shift[0], -33);
        assert_eq!(f.p2_shift[1], 0);
        assert_eq!(f.p2_shift[2], 33);
        assert_eq!(f.p2_D[1], 2.0);
    }

    #[test]
    fn fq_proxy_unit_picks_best_step() {
        big_stack(fq_proxy_unit_picks_best_step_body);
    }

    fn fq_proxy_unit_picks_best_step_body() {
        let fp = FlameParams::default();
        let mut u = Box::<FqUnit>::default();
        u.nb = 1;
        u.kmax[0] = 3;
        u.dz[0] = 10.0;
        u.dist[0][0][1] = 4.0;
        u.fb[0][0][1] = 100.0;
        u.dist[0][0][2] = 1.0;
        u.fb[0][0][2] = 300.0;
        let (mut bits, mut d) = (0.0, 0.0);
        // lambda 0.01: costs 10, 5, 4 -> k=2.
        fq_proxy_unit(&fp, &u, 0.01, &mut bits, &mut d);
        assert_eq!((bits, d), (300.0, 1.0));
        // lambda 1: costs 10, 104, 301 -> zeroed band.
        fq_proxy_unit(&fp, &u, 1.0, &mut bits, &mut d);
        assert_eq!((bits, d), (0.0, 10.0));
    }

    #[test]
    fn fq_plan_two_frames_budget() {
        big_stack(fq_plan_two_frames_budget_body);
    }

    fn fq_plan_two_frames_budget_body() {
        let mut st = Box::<FqState>::default();
        st.cap = 4;
        st.head = 0;
        st.count = 2;
        st.p.endval = 1.0;
        st.l2_last = -10.0;
        st.q = vec![frame_with_curve(), frame_with_curve()];
        // resv_max 512 bits -> R=64 bytes, r0=32.
        let budget = fq_plan(&mut st, 256, 512);
        assert_eq!(st.r0, 32);
        assert_eq!(st.rcap0, 64);
        assert!(st.Vfut < 2);
        // Budget within mean_bits +- reservoir swing.
        assert!((1000 - 8 * 32..=1000 + 8 * 32).contains(&budget));
    }
}
