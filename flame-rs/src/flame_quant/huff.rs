//! Exact Huffman cost machinery: port of flame_quant.h:7217-8570
//! (`fq_hpairs` through `fq_huff_final`; `fq_realize` at 8571
//! belongs to the rdoq chunk).
//!
//! LAME's `noquant_count_bits()` followed by
//! `best_huffman_divide()` find the exact Huffman bit count of a
//! granule, without their result (which tables, which regions).
//! Those look at some 150 ranges of whole scalefactor bands; here
//! the code lengths of every band are summed once per class of
//! tables, and a range is a difference of prefix sums
//! (flame_quant.h:7199-7204).
//!
//! Transcription notes:
//! - The NEON variant of `fq_max_i32` (flame_quant.h:7262-7269,
//!   `#ifdef FQ_NEON`) is skipped; the scalar loop it accelerates
//!   is kept verbatim and yields the same maximum. No SSE variant
//!   exists in this range.
//! - C nullable out-parameters (`int *tbl_out`, `fq_hlayout *lo`)
//!   become `Option<&mut _>`; C `const fq_hcache *hc` that may be
//!   NULL becomes `Option<&FqHcache>`. C pointer+length inputs
//!   (`ix`, `sfb`, `r01*`, `Vfut`, `saved_ix_b`) become slices;
//!   indices stay `i32` and are cast at the indexing site, as the
//!   C arithmetic is signed throughout.
//! - File-scope tables are read through [`super::fq_tables`]
//!   (`fq_hpack`/`fq_hesc`/`fq_hclass`/`fq_hcmax`/`fq_c1_pair`),
//!   and `fq_esc_tables(lin, &t1, &t2)` is the pair-returning
//!   [`super::fq_esc_tables`].
//! - The `FQ_BMAX` macro (flame_quant.h:7562, 8066) becomes the
//!   private `fq_bmax` helper with the same loop and result.
//! - Packed accumulators hold three 21-bit code-length sums (or,
//!   for the escape class, two sums plus an escape count in the
//!   top field); all packing/unpacking arithmetic is exact
//!   integer arithmetic copied from C.

use super::{fq_esc_tables, fq_tables, FqHcache, FqHctx, FqHlayout, FQ_HMASK};
use crate::tables::{ht, t32l, t33l};
use crate::takehiro::{best_huffman_divide, noquant_count_bits};
use crate::types::{
    GrInfo, LameInternalFlags, Min, SBMAX_l, LARGE_BITS, MAX_BITS_PER_CHANNEL, NORM_TYPE,
    REGION0_COUNT_LIMIT, REGION1_COUNT_LIMIT, SAMPLES_PER_GRANULE,
};

/// Port of `fq_hpairs()` (flame_quant.h:7218-7250): packed code
/// lengths of the value pairs `ix[a..b]` (a, b even offsets) under
/// table class `c` (0..5: three tables at 21 bits each; 6: the
/// escape tables, values clipped to 15, escape count in the top
/// field). Values must fit the class (the callers guarantee it
/// via the band maxima).
pub fn fq_hpairs(ix: &[i32], a: i32, b: i32, c: i32) -> u64 {
    let t = fq_tables();
    let mut acc: u64 = 0;
    let mut i = a;
    if c < 6 {
        let pack = &t.fq_hpack[c as usize];
        let (mut a0, mut a1, mut a2, mut a3) = (0u64, 0u64, 0u64, 0u64);
        while i + 7 < b {
            a0 += pack[(ix[i as usize] * 16 + ix[(i + 1) as usize]) as usize];
            a1 += pack[(ix[(i + 2) as usize] * 16 + ix[(i + 3) as usize]) as usize];
            a2 += pack[(ix[(i + 4) as usize] * 16 + ix[(i + 5) as usize]) as usize];
            a3 += pack[(ix[(i + 6) as usize] * 16 + ix[(i + 7) as usize]) as usize];
            i += 8;
        }
        acc = a0 + a1 + a2 + a3;
        while i < b {
            acc += pack[(ix[i as usize] * 16 + ix[(i + 1) as usize]) as usize];
            i += 2;
        }
    } else {
        while i < b {
            let mut x = ix[i as usize];
            let mut y = ix[(i + 1) as usize];
            let mut n: u64 = 0;
            if x >= 15 {
                x = 15;
                n += 1;
            }
            if y >= 15 {
                y = 15;
                n += 1;
            }
            acc += t.fq_hesc[(x * 16 + y) as usize] + (n << 42);
            i += 2;
        }
    }
    acc
}

/// Port of `fq_hpairs_zero()` (flame_quant.h:7253-7256): packed
/// code lengths of `n` zero lines under class `c`.
pub fn fq_hpairs_zero(n: i32, c: i32) -> u64 {
    let t = fq_tables();
    (n >> 1) as u64
        * if c < 6 {
            t.fq_hpack[c as usize][0]
        } else {
            t.fq_hesc[0]
        }
}

/// Port of `fq_max_i32()` (flame_quant.h:7259-7273): largest of
/// `a[0..n]`, floored at 0. The `FQ_NEON` block is skipped (see
/// module docs); this is the scalar loop.
pub fn fq_max_i32(a: &[i32], n: i32) -> i32 {
    let mut mx = 0;
    let mut i = 0;
    while i < n {
        if a[i as usize] > mx {
            mx = a[i as usize];
        }
        i += 1;
    }
    mx
}

/// Port of `fq_hfill()` (flame_quant.h:7276-7289): prefix sums
/// `h.ps[c]` of the per-band packed pair sums for class `c` over
/// the `h.nfull` whole bands. Bands whose maximum exceeds the
/// class contribute 0 (they can never be coded with it).
pub fn fq_hfill(h: &mut FqHctx, c: i32) {
    let t = fq_tables();
    h.ps[c as usize][0] = 0;
    for s in 0..h.nfull {
        let mut v: u64 = 0;
        if h.m[s as usize] == 0 {
            v = fq_hpairs_zero(h.sfb[(s + 1) as usize] - h.sfb[s as usize], c);
        } else if c == 6 || h.m[s as usize] <= t.fq_hcmax[c as usize] {
            v = fq_hpairs(h.ix, h.sfb[s as usize], h.sfb[(s + 1) as usize], c);
        }
        h.ps[c as usize][(s + 1) as usize] = h.ps[c as usize][s as usize] + v;
    }
    h.have |= 1 << c;
}

/// Port of `fq_hrange_t()` (flame_quant.h:7294-7344): bits of the
/// bands `s0..s1-1` and the lines from the end of those up to
/// `end`; `mx` is the largest value in all of that. With
/// `tbl_out`, also the best table (0 when `mx == 0`).
pub fn fq_hrange_t(
    h: &mut FqHctx,
    s0: i32,
    s1: i32,
    end: i32,
    mx: i32,
    tbl_out: Option<&mut i32>,
) -> i32 {
    const FIRST: [i32; 6] = [1, 2, 5, 7, 10, 13];
    const COUNT: [i32; 6] = [1, 2, 2, 3, 3, 3];
    if mx == 0 {
        if let Some(tbl_out) = tbl_out {
            *tbl_out = 0;
        }
        return 0;
    }
    let t = fq_tables();
    let c = if mx > 15 {
        6
    } else {
        t.fq_hclass[mx as usize] as i32
    };
    if (h.have >> c) & 1 == 0 {
        fq_hfill(h, c);
    }
    let mut acc = h.ps[c as usize][s1 as usize] - h.ps[c as usize][s0 as usize];
    if end > h.sfb[s1 as usize] {
        if s1 == h.nfull && end == h.tail_end {
            if (h.tail_have >> c) & 1 == 0 {
                h.tail_acc[c as usize] = fq_hpairs(h.ix, h.sfb[s1 as usize], end, c);
                h.tail_have |= 1 << c;
            }
            acc += h.tail_acc[c as usize];
        } else {
            acc += fq_hpairs(h.ix, h.sfb[s1 as usize], end, c);
        }
    }
    if c < 6 {
        let mut bits = (acc & FQ_HMASK) as i32;
        let mut bt = 0;
        let b1 = ((acc >> 21) & FQ_HMASK) as i32;
        let b2 = (acc >> 42) as i32;
        if b1 < bits {
            bits = b1;
            bt = 1;
        }
        if b2 < bits {
            bits = b2;
            bt = 2;
        }
        if let Some(tbl_out) = tbl_out {
            let tt = FIRST[c as usize] + Min(bt, COUNT[c as usize] - 1);
            *tbl_out = if tt == 14 { 16 } else { tt };
        }
        bits
    } else {
        // the tables whose escapes are long enough, as
        // choose_table() picks them
        let lin = mx - 15;
        let n = (acc >> 42) as i32;
        let (t1, t2) = fq_esc_tables(lin);
        let b1 = (acc & FQ_HMASK) as i32 + n * ht[t1 as usize].xlen as i32;
        let b2 = ((acc >> 21) & FQ_HMASK) as i32 + n * ht[t2 as usize].xlen as i32;
        if b1 > b2 {
            if let Some(tbl_out) = tbl_out {
                *tbl_out = t2 as i32;
            }
            return b2;
        }
        if let Some(tbl_out) = tbl_out {
            *tbl_out = t1 as i32;
        }
        b1
    }
}

/// Port of `fq_hrange()` (flame_quant.h:7347-7350): [`fq_hrange_t`]
/// without the table.
pub fn fq_hrange(h: &mut FqHctx, s0: i32, s1: i32, end: i32, mx: i32) -> i32 {
    fq_hrange_t(h, s0, s1, end, mx, None)
}

/// Port of `fq_hrange_whole_ex()` (flame_quant.h:7354-7380): fast
/// whole-band range bit counter (no tail, no layout output) for
/// the `fq_huff_bits_ex` r0/r1 search.
pub fn fq_hrange_whole_ex(h: &mut FqHctx, s0: i32, s1: i32, mx: i32) -> i32 {
    if mx == 0 {
        return 0;
    }
    let t = fq_tables();
    let c = if mx > 15 {
        6
    } else {
        t.fq_hclass[mx as usize] as i32
    };
    if (h.have >> c) & 1 == 0 {
        fq_hfill(h, c);
    }
    let acc = h.ps[c as usize][s1 as usize] - h.ps[c as usize][s0 as usize];
    if c < 6 {
        let mut bits = (acc & FQ_HMASK) as i32;
        let b1 = ((acc >> 21) & FQ_HMASK) as i32;
        let b2 = (acc >> 42) as i32;
        bits = if b1 < bits { b1 } else { bits };
        bits = if b2 < bits { b2 } else { bits };
        bits
    } else {
        let lin = mx - 15;
        let n = (acc >> 42) as i32;
        let (t1, t2) = fq_esc_tables(lin);
        let b1 = (acc & FQ_HMASK) as i32 + n * ht[t1 as usize].xlen as i32;
        let b2 = ((acc >> 21) & FQ_HMASK) as i32 + n * ht[t2 as usize].xlen as i32;
        if b1 > b2 {
            b2
        } else {
            b1
        }
    }
}

/// Port of `fq_hdivide_ex()` (flame_quant.h:7383-7420):
/// `recalc_divide_sub()`: the best split with the last region
/// ending at `bigv`, given the precomputed best two-region costs
/// `r01` (and their splits/tables) indexed by `r2 - 2`. Improves
/// on `best`; the winning layout goes to `lo` when present.
#[allow(clippy::too_many_arguments)]
pub fn fq_hdivide_ex(
    h: &mut FqHctx,
    r01: &[i32],
    r01_r0: &[i32],
    r01_t0: &[i32],
    r01_t1: &[i32],
    bigv: i32,
    count1: i32,
    c1bits: i32,
    c1tbl: i32,
    mut best: i32,
    mut lo: Option<&mut FqHlayout>,
) -> i32 {
    let mut nfull = 0;
    let mut mx = 0;
    // largest value from each band up to bigv
    let mut tmax = [0i32; SBMAX_l + 1];
    while nfull < h.nfull && h.sfb[(nfull + 1) as usize] <= bigv {
        nfull += 1;
    }
    for i in h.sfb[nfull as usize]..bigv {
        mx = if h.ix[i as usize] > mx {
            h.ix[i as usize]
        } else {
            mx
        };
    }
    tmax[nfull as usize] = mx;
    for r2 in (0..nfull).rev() {
        mx = if h.m[r2 as usize] > mx {
            h.m[r2 as usize]
        } else {
            mx
        };
        tmax[r2 as usize] = mx;
    }
    for r2 in 2..(SBMAX_l + 1) as i32 {
        let mut t2 = 0;
        if h.sfb[r2 as usize] >= bigv {
            break;
        }
        let mut bits = r01[(r2 - 2) as usize] + c1bits;
        if best <= bits {
            break;
        }
        bits += fq_hrange_t(
            h,
            r2,
            nfull,
            bigv,
            tmax[r2 as usize],
            if lo.is_some() { Some(&mut t2) } else { None },
        );
        if best <= bits {
            continue;
        }
        best = bits;
        if let Some(lo) = lo.as_deref_mut() {
            lo.bigv = bigv;
            lo.c1_end = count1;
            lo.c1tbl = c1tbl;
            lo.c1bits = c1bits;
            lo.r0c = r01_r0[(r2 - 2) as usize];
            lo.r1c = r2 - 2 - r01_r0[(r2 - 2) as usize];
            lo.r0_end = h.sfb[(r01_r0[(r2 - 2) as usize] + 1) as usize];
            lo.r1_end = h.sfb[r2 as usize];
            lo.tbl[0] = r01_t0[(r2 - 2) as usize];
            lo.tbl[1] = r01_t1[(r2 - 2) as usize];
            lo.tbl[2] = t2;
        }
    }
    best
}

/// Port of `FQ_ZRUN_MIN` (flame_quant.h:7436): shortest run of
/// zeros, in lines, that is worth a try.
pub const FQ_ZRUN_MIN: i32 = 16;
/// Port of `FQ_ZRUN_MAX` (flame_quant.h:7437): most runs tried.
pub const FQ_ZRUN_MAX: i32 = 3;

/// Port of `fq_zrun_try()` (flame_quant.h:7439-7487). LAME's
/// count puts every trailing quad of values up to 1 into the
/// count1 region; where bands of zeros sit below sparse high
/// lines (air coding makes these), that pays a bit for each quad
/// of zeros, while big values that end above the zeros skip them
/// for nothing in a region with table 0. `best` is the count
/// with the big values ending at `bigv`; returns the least of
/// that and the counts with them ending at the first nonzero
/// line above each run of bands of zeros, with the layout of the
/// least in `lo`. `hc`, when there is one, saves finding the
/// largest value of each band.
#[allow(clippy::too_many_arguments)]
pub fn fq_zrun_try(
    gfc: &LameInternalFlags,
    gi: &GrInfo,
    hc: Option<&FqHcache>,
    mut lo: Option<&mut FqHlayout>,
    count1: i32,
    bigv: i32,
    mut best: i32,
) -> i32 {
    let ix = &gi.quant.l3_enc;
    let sfb = &gfc.scalefac_band.l;
    let mut s = 0;
    let mut run0 = -1;
    let mut n = 0;
    if count1 - bigv < FQ_ZRUN_MIN + 8 {
        return best;
    }
    while sfb[s as usize] < bigv {
        s += 1;
    }
    while s < SBMAX_l as i32 && sfb[s as usize] < count1 && n < FQ_ZRUN_MAX {
        let m = match hc {
            Some(hc) => hc.bm[s as usize],
            None => {
                let mut m = 0;
                for i in sfb[s as usize]..sfb[(s + 1) as usize] {
                    m |= ix[i as usize];
                }
                m
            }
        };
        if m == 0 {
            if run0 < 0 {
                run0 = sfb[s as usize];
            }
        } else if run0 >= 0 {
            let mut bv = sfb[s as usize];
            let mut a1 = 0;
            let mut a2 = 0;
            let mut lo2 = FqHlayout::default();
            while ix[bv as usize] == 0 {
                bv += 1;
            }
            bv &= !1;
            // the quads count down from the end of the count1
            // region: keep them aligned
            let c1n = count1 + ((count1 - bv) & 2);
            if bv - run0 >= FQ_ZRUN_MIN && c1n <= SAMPLES_PER_GRANULE as i32 {
                let mut j = bv;
                while j < c1n {
                    let p = ((ix[j as usize] * 2 + ix[(j + 1) as usize]) * 2
                        + ix[(j + 2) as usize])
                        * 2
                        + ix[(j + 3) as usize];
                    a1 += t32l[p as usize] as i32;
                    a2 += t33l[p as usize] as i32;
                    j += 4;
                }
                let bits = fq_huff_bits_core(
                    gfc,
                    gi,
                    hc,
                    if lo.is_some() { Some(&mut lo2) } else { None },
                    c1n,
                    bv,
                    if a1 > a2 { a2 } else { a1 },
                    if a1 > a2 { 1 } else { 0 },
                );
                if bits < best {
                    best = bits;
                    if let Some(lo) = lo.as_deref_mut() {
                        *lo = lo2;
                    }
                }
                n += 1;
            }
            run0 = -1;
        }
        s += 1;
    }
    best
}

/// Port of `fq_huff_bits_ex()` (flame_quant.h:7491-7515): the
/// exact Huffman bit count of the granule (big values + count1
/// quads), with the winning layout in `lo` when present.
pub fn fq_huff_bits_ex(gfc: &LameInternalFlags, gi: &GrInfo, lo: Option<&mut FqHlayout>) -> i32 {
    let ix = &gi.quant.l3_enc;
    let mut i = Min(
        SAMPLES_PER_GRANULE as i32,
        ((gi.granule.max_nonzero_coeff + 2) >> 1) << 1,
    );
    while i > 1 {
        if ix[(i - 1) as usize] | ix[(i - 2) as usize] != 0 {
            break;
        }
        i -= 2;
    }
    let count1 = i;
    let mut a1 = 0;
    let mut a2 = 0;
    while i > 3 {
        let x4 = ix[(i - 4) as usize];
        let x3 = ix[(i - 3) as usize];
        let x2 = ix[(i - 2) as usize];
        let x1 = ix[(i - 1) as usize];
        if (x4 | x3 | x2 | x1) as u32 > 1 {
            break;
        }
        let p = ((x4 * 2 + x3) * 2 + x2) * 2 + x1;
        a1 += t32l[p as usize] as i32;
        a2 += t33l[p as usize] as i32;
        i -= 4;
    }
    let c1tbl = if a1 > a2 { 1 } else { 0 };
    let c1bits = if c1tbl != 0 { a2 } else { a1 };
    let bigv = i;
    // C evaluates fq_huff_bits_core(...) before the fq_zrun_try
    // call; both write through lo, in that order.
    let mut lo = lo;
    let core = fq_huff_bits_core(
        gfc,
        gi,
        None,
        lo.as_deref_mut(),
        count1,
        bigv,
        c1bits,
        c1tbl,
    );
    fq_zrun_try(gfc, gi, None, lo, count1, bigv, core)
}

/// Port of the `FQ_BMAX` macro (flame_quant.h:7562, 8066):
/// largest band maximum of `h.m[s0..s1]`, floored at 0.
fn fq_bmax(h: &FqHctx, s0: i32, s1: i32) -> i32 {
    let mut mx = 0;
    for s in s0..s1 {
        mx = if h.m[s as usize] > mx {
            h.m[s as usize]
        } else {
            mx
        };
    }
    mx
}

/// Port of `fq_huff_bits_core()` (flame_quant.h:7521-7777): the
/// count for a given end of the big values: the best tables and
/// regions for `[0, bigv)`, with `[bigv, count1)` as count1
/// quads that cost `c1bits` with table `c1tbl`. `hc`, when
/// present, supplies the band maxima.
#[allow(clippy::too_many_arguments)]
pub fn fq_huff_bits_core(
    gfc: &LameInternalFlags,
    gi: &GrInfo,
    hc: Option<&FqHcache>,
    mut lo: Option<&mut FqHlayout>,
    count1: i32,
    bigv: i32,
    c1bits: i32,
    c1tbl: i32,
) -> i32 {
    let ix = &gi.quant.l3_enc;
    let sfb = &gfc.scalefac_band.l;
    if bigv == 0 {
        if let Some(lo) = lo.as_deref_mut() {
            *lo = FqHlayout::default();
            lo.c1_end = count1;
            lo.c1tbl = c1tbl;
            lo.c1bits = c1bits;
        }
        return c1bits;
    }

    let mut h = FqHctx {
        ix: &gi.quant.l3_enc[..],
        sfb: &gfc.scalefac_band.l[..],
        ..FqHctx::default()
    };
    h.tail_end = bigv;
    let mut s = 0;
    match hc {
        Some(hc) => {
            while s < SBMAX_l as i32 && sfb[(s + 1) as usize] <= bigv {
                h.m[s as usize] = hc.bm[s as usize];
                s += 1;
            }
        }
        None => {
            while s < SBMAX_l as i32 && sfb[(s + 1) as usize] <= bigv {
                let mut mx = 0;
                for i in sfb[s as usize]..sfb[(s + 1) as usize] {
                    mx = if ix[i as usize] > mx {
                        ix[i as usize]
                    } else {
                        mx
                    };
                }
                h.m[s as usize] = mx;
                s += 1;
            }
        }
    }
    h.nfull = s;
    let nfull = h.nfull;
    // largest value from each band up to bigv
    let mut tmax = [0i32; SBMAX_l + 1];
    let mut mx = 0;
    for i in sfb[s as usize]..bigv {
        mx = if ix[i as usize] > mx {
            ix[i as usize]
        } else {
            mx
        };
    }
    tmax[s as usize] = mx;
    for s in (0..h.nfull).rev() {
        mx = if h.m[s as usize] > mx {
            h.m[s as usize]
        } else {
            mx
        };
        tmax[s as usize] = mx;
    }

    // noquant_count_bits(): the regions that suit the number of
    // big values
    let r0c = gfc.sv_qnt.bv_scf[(bigv - 2) as usize] as i32;
    let r1c = gfc.sv_qnt.bv_scf[(bigv - 1) as usize] as i32;
    let a2 = sfb[(r0c + r1c + 2) as usize];
    let a1 = sfb[(r0c + 1) as usize];
    let mut bits = c1bits;
    {
        let (mut t0, mut t1, mut t2) = (0, 0, 0);
        if a2 < bigv {
            bits += fq_hrange_t(
                &mut h,
                r0c + r1c + 2,
                nfull,
                bigv,
                tmax[(r0c + r1c + 2) as usize],
                if lo.is_some() { Some(&mut t2) } else { None },
            );
        }
        if a1 >= bigv {
            bits += fq_hrange_t(
                &mut h,
                0,
                nfull,
                bigv,
                tmax[0],
                if lo.is_some() { Some(&mut t0) } else { None },
            );
        } else {
            let mx = fq_bmax(&h, 0, r0c + 1);
            bits += fq_hrange_t(
                &mut h,
                0,
                r0c + 1,
                a1,
                mx,
                if lo.is_some() { Some(&mut t0) } else { None },
            );
            if a2 >= bigv {
                bits += fq_hrange_t(
                    &mut h,
                    r0c + 1,
                    nfull,
                    bigv,
                    tmax[(r0c + 1) as usize],
                    if lo.is_some() { Some(&mut t1) } else { None },
                );
            } else {
                let mx = fq_bmax(&h, r0c + 1, r0c + r1c + 2);
                bits += fq_hrange_t(
                    &mut h,
                    r0c + 1,
                    r0c + r1c + 2,
                    a2,
                    mx,
                    if lo.is_some() { Some(&mut t1) } else { None },
                );
            }
        }
        if let Some(lo) = lo.as_deref_mut() {
            lo.bigv = bigv;
            lo.c1_end = count1;
            lo.c1tbl = c1tbl;
            lo.c1bits = c1bits;
            lo.r0c = r0c;
            lo.r1c = r1c;
            lo.r0_end = a1;
            lo.r1_end = a2;
            lo.tbl[0] = t0;
            lo.tbl[1] = t1;
            lo.tbl[2] = t2;
        }
    }
    let mut best = bits;

    // Fast exact r2-lower-bound pruned search when count1+2
    // cannot trigger (~90% of calls)
    if (ix[(bigv - 2) as usize] | ix[(bigv - 1) as usize]) as u32 > 1
        || count1 + 2 > SAMPLES_PER_GRANULE as i32
        || ix[(count1 - 2) as usize] | ix[(count1 - 1) as usize] == 0
    {
        // (or count1 was moved up to align the quads)
        let mut r2_hi = 1;
        let mut best_r0 = -1;
        let mut best_r1 = -1;
        let mut r2bits = [0i32; SBMAX_l + 1];
        let mut r2min = [0i32; SBMAX_l + 1];
        while r2_hi + 1 < (SBMAX_l + 1) as i32 && sfb[(r2_hi + 1) as usize] < bigv {
            r2_hi += 1;
        }
        if r2_hi >= 2 {
            for r2 in 2..=r2_hi {
                r2bits[r2 as usize] = fq_hrange_t(&mut h, r2, nfull, bigv, tmax[r2 as usize], None);
            }
            r2min[r2_hi as usize] = r2bits[r2_hi as usize];
            for r2 in (2..r2_hi).rev() {
                r2min[r2 as usize] = if r2bits[r2 as usize] < r2min[(r2 + 1) as usize] {
                    r2bits[r2 as usize]
                } else {
                    r2min[(r2 + 1) as usize]
                };
            }
            let mut mx = 0;
            for r0 in 0..REGION0_COUNT_LIMIT {
                let mut mx1 = 0;
                if r0 + 2 > r2_hi {
                    break;
                }
                mx = if h.m[r0 as usize] > mx {
                    h.m[r0 as usize]
                } else {
                    mx
                };
                let r0bits = fq_hrange_whole_ex(&mut h, 0, r0 + 1, mx);
                if r0bits + c1bits + r2min[r2_hi as usize] >= best {
                    break;
                }
                let mut r2_lim = r0 + REGION1_COUNT_LIMIT + 1;
                if r2_lim > r2_hi {
                    r2_lim = r2_hi;
                }
                if r0bits + c1bits + r2min[r2_lim as usize] >= best {
                    continue;
                }
                for r1 in 0..REGION1_COUNT_LIMIT {
                    let r2c = r0 + r1 + 2;
                    if r2c > r2_hi {
                        break;
                    }
                    mx1 = if h.m[(r0 + r1 + 1) as usize] > mx1 {
                        h.m[(r0 + r1 + 1) as usize]
                    } else {
                        mx1
                    };
                    let r1bits = fq_hrange_whole_ex(&mut h, r0 + 1, r2c, mx1);
                    if r0bits + r1bits + c1bits + r2min[r2_lim as usize] >= best {
                        break;
                    }
                    let tot = r0bits + r1bits + r2bits[r2c as usize] + c1bits;
                    if tot < best {
                        best = tot;
                        best_r0 = r0;
                        best_r1 = r1;
                    }
                }
            }
            if lo.is_some() && best_r0 >= 0 {
                let (mut t0, mut t1, mut t2) = (0, 0, 0);
                let (mut mx0_w, mut mx1_w) = (0, 0);
                let r2_w = best_r0 + best_r1 + 2;
                for s in 0..best_r0 + 1 {
                    mx0_w = if h.m[s as usize] > mx0_w {
                        h.m[s as usize]
                    } else {
                        mx0_w
                    };
                }
                for s in best_r0 + 1..r2_w {
                    mx1_w = if h.m[s as usize] > mx1_w {
                        h.m[s as usize]
                    } else {
                        mx1_w
                    };
                }
                fq_hrange_t(
                    &mut h,
                    0,
                    best_r0 + 1,
                    sfb[(best_r0 + 1) as usize],
                    mx0_w,
                    Some(&mut t0),
                );
                fq_hrange_t(
                    &mut h,
                    best_r0 + 1,
                    r2_w,
                    sfb[r2_w as usize],
                    mx1_w,
                    Some(&mut t1),
                );
                fq_hrange_t(
                    &mut h,
                    r2_w,
                    nfull,
                    bigv,
                    tmax[r2_w as usize],
                    Some(&mut t2),
                );
                if let Some(lo) = lo.as_deref_mut() {
                    lo.bigv = bigv;
                    lo.c1_end = count1;
                    lo.c1tbl = c1tbl;
                    lo.c1bits = c1bits;
                    lo.r0c = best_r0;
                    lo.r1c = best_r1;
                    lo.r0_end = sfb[(best_r0 + 1) as usize];
                    lo.r1_end = sfb[r2_w as usize];
                    lo.tbl[0] = t0;
                    lo.tbl[1] = t1;
                    lo.tbl[2] = t2;
                }
            }
        }
        return best;
    }

    // best_huffman_divide(): r2min-pruned search across both
    // bigv and i2=count1+2
    {
        let mut i2 = count1 + 2;
        let mut a1_2 = 0;
        let mut a2_2 = 0;
        let mut r2_hi = 1;
        let mut nfull2 = 0;
        let mut mx2 = 0;
        let mut tmax2 = [0i32; SBMAX_l + 1];
        let mut r2c_min = [0i32; SBMAX_l + 1];
        let mut r2min = [0i32; SBMAX_l + 1];
        let mut r2_use2 = [0u8; SBMAX_l + 1];
        let mut best_r0 = -1;
        let mut best_r1 = -1;
        let mut best_use2 = 0;
        while i2 > bigv {
            let p = ((ix[(i2 - 4) as usize] * 2 + ix[(i2 - 3) as usize]) * 2
                + ix[(i2 - 2) as usize])
                * 2
                + ix[(i2 - 1) as usize];
            a1_2 += t32l[p as usize] as i32;
            a2_2 += t33l[p as usize] as i32;
            i2 -= 4;
        }
        let c1t2 = if a1_2 > a2_2 { 1 } else { 0 };
        let c1bits2 = if c1t2 != 0 { a2_2 } else { a1_2 };
        while r2_hi + 1 < (SBMAX_l + 1) as i32 && sfb[(r2_hi + 1) as usize] < bigv {
            r2_hi += 1;
        }
        if r2_hi >= 2 {
            while nfull2 < h.nfull && sfb[(nfull2 + 1) as usize] <= i2 {
                nfull2 += 1;
            }
            for i in sfb[nfull2 as usize]..i2 {
                mx2 = if ix[i as usize] > mx2 {
                    ix[i as usize]
                } else {
                    mx2
                };
            }
            tmax2[nfull2 as usize] = mx2;
            for r2 in (0..nfull2).rev() {
                mx2 = if h.m[r2 as usize] > mx2 {
                    h.m[r2 as usize]
                } else {
                    mx2
                };
                tmax2[r2 as usize] = mx2;
            }
            for r2 in 2..=r2_hi {
                let b_v1 = c1bits + fq_hrange_t(&mut h, r2, nfull, bigv, tmax[r2 as usize], None);
                let mut b_v2 = LARGE_BITS;
                if sfb[r2 as usize] < i2 {
                    b_v2 = c1bits2 + fq_hrange_t(&mut h, r2, nfull2, i2, tmax2[r2 as usize], None);
                }
                if b_v2 < b_v1 {
                    r2c_min[r2 as usize] = b_v2;
                    r2_use2[r2 as usize] = 1;
                } else {
                    r2c_min[r2 as usize] = b_v1;
                    r2_use2[r2 as usize] = 0;
                }
            }
            r2min[r2_hi as usize] = r2c_min[r2_hi as usize];
            for r2 in (2..r2_hi).rev() {
                r2min[r2 as usize] = if r2c_min[r2 as usize] < r2min[(r2 + 1) as usize] {
                    r2c_min[r2 as usize]
                } else {
                    r2min[(r2 + 1) as usize]
                };
            }
            let mut mx = 0;
            for r0 in 0..REGION0_COUNT_LIMIT {
                let mut mx1 = 0;
                if r0 + 2 > r2_hi {
                    break;
                }
                mx = if h.m[r0 as usize] > mx {
                    h.m[r0 as usize]
                } else {
                    mx
                };
                let r0bits = fq_hrange_whole_ex(&mut h, 0, r0 + 1, mx);
                if r0bits + r2min[r2_hi as usize] >= best {
                    break;
                }
                let mut r2_lim = r0 + REGION1_COUNT_LIMIT + 1;
                if r2_lim > r2_hi {
                    r2_lim = r2_hi;
                }
                if r0bits + r2min[r2_lim as usize] >= best {
                    continue;
                }
                for r1 in 0..REGION1_COUNT_LIMIT {
                    let r2c = r0 + r1 + 2;
                    if r2c > r2_hi {
                        break;
                    }
                    mx1 = if h.m[(r0 + r1 + 1) as usize] > mx1 {
                        h.m[(r0 + r1 + 1) as usize]
                    } else {
                        mx1
                    };
                    let r1bits = fq_hrange_whole_ex(&mut h, r0 + 1, r2c, mx1);
                    if r0bits + r1bits + r2min[r2_lim as usize] >= best {
                        break;
                    }
                    let tot = r0bits + r1bits + r2c_min[r2c as usize];
                    if tot < best {
                        best = tot;
                        best_r0 = r0;
                        best_r1 = r1;
                        best_use2 = r2_use2[r2c as usize] as i32;
                    }
                }
            }
            if lo.is_some() && best_r0 >= 0 {
                let (mut t0, mut t1, mut t2) = (0, 0, 0);
                let (mut mx0_w, mut mx1_w) = (0, 0);
                let r2_w = best_r0 + best_r1 + 2;
                for s in 0..best_r0 + 1 {
                    mx0_w = if h.m[s as usize] > mx0_w {
                        h.m[s as usize]
                    } else {
                        mx0_w
                    };
                }
                for s in best_r0 + 1..r2_w {
                    mx1_w = if h.m[s as usize] > mx1_w {
                        h.m[s as usize]
                    } else {
                        mx1_w
                    };
                }
                fq_hrange_t(
                    &mut h,
                    0,
                    best_r0 + 1,
                    sfb[(best_r0 + 1) as usize],
                    mx0_w,
                    Some(&mut t0),
                );
                fq_hrange_t(
                    &mut h,
                    best_r0 + 1,
                    r2_w,
                    sfb[r2_w as usize],
                    mx1_w,
                    Some(&mut t1),
                );
                if best_use2 != 0 {
                    fq_hrange_t(
                        &mut h,
                        r2_w,
                        nfull2,
                        i2,
                        tmax2[r2_w as usize],
                        Some(&mut t2),
                    );
                    if let Some(lo) = lo.as_deref_mut() {
                        lo.bigv = i2;
                        lo.c1_end = count1 + 2;
                        lo.c1tbl = c1t2;
                        lo.c1bits = c1bits2;
                    }
                } else {
                    fq_hrange_t(
                        &mut h,
                        r2_w,
                        nfull,
                        bigv,
                        tmax[r2_w as usize],
                        Some(&mut t2),
                    );
                    if let Some(lo) = lo.as_deref_mut() {
                        lo.bigv = bigv;
                        lo.c1_end = count1;
                        lo.c1tbl = c1tbl;
                        lo.c1bits = c1bits;
                    }
                }
                if let Some(lo) = lo.as_deref_mut() {
                    lo.r0c = best_r0;
                    lo.r1c = best_r1;
                    lo.r0_end = sfb[(best_r0 + 1) as usize];
                    lo.r1_end = sfb[r2_w as usize];
                    lo.tbl[0] = t0;
                    lo.tbl[1] = t1;
                    lo.tbl[2] = t2;
                }
            }
        }
        best
    }
}

/// Port of `fq_huff_bits()` (flame_quant.h:7781-7784): the exact
/// Huffman bit count of the granule, no layout.
pub fn fq_huff_bits(gfc: &LameInternalFlags, gi: &GrInfo) -> i32 {
    fq_huff_bits_ex(gfc, gi, None)
}

// Incremental per-band Huffman bit cache for NORM_TYPE long
// blocks (flame_quant.h:7786-7790). Maintains per-band max
// values and per-class pair bit sums so modifying a single band
// (e.g. during sf_polish or RDOQ Pass 4) only re-scans that
// band's lines instead of all 576 lines.

/// Port of `fq_hcache_init()` (flame_quant.h:7793-7799): band
/// maxima from `ix`; no class sums yet.
pub fn fq_hcache_init(hc: &mut FqHcache, ix: &[i32], sfb: &[i32]) {
    hc.have_cls = 0;
    for s in 0..SBMAX_l as i32 {
        hc.bm[s as usize] = fq_max_i32(
            &ix[sfb[s as usize] as usize..],
            sfb[(s + 1) as usize] - sfb[s as usize],
        );
    }
}

/// Port of `fq_hcache_update_band()` (flame_quant.h:7802-7819):
/// refresh band `b`'s maximum and every cached class sum for it
/// after its lines changed.
pub fn fq_hcache_update_band(hc: &mut FqHcache, ix: &[i32], sfb: &[i32], b: i32) {
    let t = fq_tables();
    let n = sfb[(b + 1) as usize] - sfb[b as usize];
    let mx = fq_max_i32(&ix[sfb[b as usize] as usize..], n);
    hc.bm[b as usize] = mx;
    if mx == 0 {
        for c in 0..7 {
            if (hc.have_cls >> c) & 1 != 0 {
                hc.bacc[c as usize][b as usize] = fq_hpairs_zero(n, c);
            }
        }
    } else {
        for c in 0..7 {
            if (hc.have_cls >> c) & 1 != 0 {
                hc.bacc[c as usize][b as usize] = if c == 6 || mx <= t.fq_hcmax[c as usize] {
                    fq_hpairs(ix, sfb[b as usize], sfb[(b + 1) as usize], c)
                } else {
                    0
                };
            }
        }
    }
}

/// Port of `fq_hfill_cached()` (flame_quant.h:7822-7839): like
/// [`fq_hfill`], but the per-band sums come from (and fill) the
/// cache `hc`.
pub fn fq_hfill_cached(h: &mut FqHctx, hc: &mut FqHcache, c: i32) {
    let t = fq_tables();
    if (hc.have_cls >> c) & 1 == 0 {
        for s in 0..SBMAX_l as i32 {
            let bm = hc.bm[s as usize];
            if bm == 0 {
                hc.bacc[c as usize][s as usize] =
                    fq_hpairs_zero(h.sfb[(s + 1) as usize] - h.sfb[s as usize], c);
            } else {
                hc.bacc[c as usize][s as usize] = if c == 6 || bm <= t.fq_hcmax[c as usize] {
                    fq_hpairs(h.ix, h.sfb[s as usize], h.sfb[(s + 1) as usize], c)
                } else {
                    0
                };
            }
        }
        hc.have_cls |= 1 << c;
    }
    h.ps[c as usize][0] = 0;
    for s in 0..h.nfull {
        h.ps[c as usize][(s + 1) as usize] =
            h.ps[c as usize][s as usize] + hc.bacc[c as usize][s as usize];
    }
    h.have |= 1 << c;
}

/// Port of `fq_hrange_ct()` (flame_quant.h:7842-7892): cached
/// twin of [`fq_hrange_t`].
pub fn fq_hrange_ct(
    h: &mut FqHctx,
    hc: &mut FqHcache,
    s0: i32,
    s1: i32,
    end: i32,
    mx: i32,
    tbl_out: Option<&mut i32>,
) -> i32 {
    const FIRST: [i32; 6] = [1, 2, 5, 7, 10, 13];
    const COUNT: [i32; 6] = [1, 2, 2, 3, 3, 3];
    if mx == 0 {
        if let Some(tbl_out) = tbl_out {
            *tbl_out = 0;
        }
        return 0;
    }
    let t = fq_tables();
    let c = if mx > 15 {
        6
    } else {
        t.fq_hclass[mx as usize] as i32
    };
    if (h.have >> c) & 1 == 0 {
        fq_hfill_cached(h, hc, c);
    }
    let mut acc = h.ps[c as usize][s1 as usize] - h.ps[c as usize][s0 as usize];
    if end > h.sfb[s1 as usize] {
        if s1 == h.nfull && end == h.tail_end {
            if (h.tail_have >> c) & 1 == 0 {
                h.tail_acc[c as usize] = fq_hpairs(h.ix, h.sfb[s1 as usize], end, c);
                h.tail_have |= 1 << c;
            }
            acc += h.tail_acc[c as usize];
        } else {
            acc += fq_hpairs(h.ix, h.sfb[s1 as usize], end, c);
        }
    }
    if c < 6 {
        let mut bits = (acc & FQ_HMASK) as i32;
        let mut bt = 0;
        let b1 = ((acc >> 21) & FQ_HMASK) as i32;
        let b2 = (acc >> 42) as i32;
        if b1 < bits {
            bits = b1;
            bt = 1;
        }
        if b2 < bits {
            bits = b2;
            bt = 2;
        }
        if let Some(tbl_out) = tbl_out {
            let tt = FIRST[c as usize] + Min(bt, COUNT[c as usize] - 1);
            *tbl_out = if tt == 14 { 16 } else { tt };
        }
        bits
    } else {
        let lin = mx - 15;
        let n = (acc >> 42) as i32;
        let (t1, t2) = fq_esc_tables(lin);
        let b1 = (acc & FQ_HMASK) as i32 + n * ht[t1 as usize].xlen as i32;
        let b2 = ((acc >> 21) & FQ_HMASK) as i32 + n * ht[t2 as usize].xlen as i32;
        if b1 > b2 {
            if let Some(tbl_out) = tbl_out {
                *tbl_out = t2 as i32;
            }
            return b2;
        }
        if let Some(tbl_out) = tbl_out {
            *tbl_out = t1 as i32;
        }
        b1
    }
}

/// Port of `fq_hrange_whole_fast()` (flame_quant.h:7895-7920):
/// fast whole-band range bit counter (no tail, no layout
/// output) for the r0/r1 search, cached twin of
/// [`fq_hrange_whole_ex`].
pub fn fq_hrange_whole_fast(h: &mut FqHctx, hc: &mut FqHcache, s0: i32, s1: i32, mx: i32) -> i32 {
    if mx == 0 {
        return 0;
    }
    let t = fq_tables();
    let c = if mx > 15 {
        6
    } else {
        t.fq_hclass[mx as usize] as i32
    };
    if (h.have >> c) & 1 == 0 {
        fq_hfill_cached(h, hc, c);
    }
    let acc = h.ps[c as usize][s1 as usize] - h.ps[c as usize][s0 as usize];
    if c < 6 {
        let mut bits = (acc & FQ_HMASK) as i32;
        let b1 = ((acc >> 21) & FQ_HMASK) as i32;
        let b2 = (acc >> 42) as i32;
        bits = if b1 < bits { b1 } else { bits };
        bits = if b2 < bits { b2 } else { bits };
        bits
    } else {
        let lin = mx - 15;
        let n = (acc >> 42) as i32;
        let (t1, t2) = fq_esc_tables(lin);
        let b1 = (acc & FQ_HMASK) as i32 + n * ht[t1 as usize].xlen as i32;
        let b2 = ((acc >> 21) & FQ_HMASK) as i32 + n * ht[t2 as usize].xlen as i32;
        if b1 > b2 {
            b2
        } else {
            b1
        }
    }
}

/// Port of `fq_hdivide_ct()` (flame_quant.h:7923-7960): cached
/// twin of [`fq_hdivide_ex`].
#[allow(clippy::too_many_arguments)]
pub fn fq_hdivide_ct(
    h: &mut FqHctx,
    hc: &mut FqHcache,
    r01: &[i32],
    r01_r0: &[i32],
    r01_t0: &[i32],
    r01_t1: &[i32],
    bigv: i32,
    count1: i32,
    c1bits: i32,
    c1tbl: i32,
    mut best: i32,
    mut lo: Option<&mut FqHlayout>,
) -> i32 {
    let mut nfull = 0;
    let mut mx = 0;
    let mut tmax = [0i32; SBMAX_l + 1];
    while nfull < h.nfull && h.sfb[(nfull + 1) as usize] <= bigv {
        nfull += 1;
    }
    for i in h.sfb[nfull as usize]..bigv {
        mx = if h.ix[i as usize] > mx {
            h.ix[i as usize]
        } else {
            mx
        };
    }
    tmax[nfull as usize] = mx;
    for r2 in (0..nfull).rev() {
        mx = if h.m[r2 as usize] > mx {
            h.m[r2 as usize]
        } else {
            mx
        };
        tmax[r2 as usize] = mx;
    }
    for r2 in 2..(SBMAX_l + 1) as i32 {
        let mut t2 = 0;
        if h.sfb[r2 as usize] >= bigv {
            break;
        }
        let mut bits = r01[(r2 - 2) as usize] + c1bits;
        if best <= bits {
            break;
        }
        bits += fq_hrange_ct(
            h,
            hc,
            r2,
            nfull,
            bigv,
            tmax[r2 as usize],
            if lo.is_some() { Some(&mut t2) } else { None },
        );
        if best <= bits {
            continue;
        }
        best = bits;
        if let Some(lo) = lo.as_deref_mut() {
            lo.bigv = bigv;
            lo.c1_end = count1;
            lo.c1tbl = c1tbl;
            lo.c1bits = c1bits;
            lo.r0c = r01_r0[(r2 - 2) as usize];
            lo.r1c = r2 - 2 - r01_r0[(r2 - 2) as usize];
            lo.r0_end = h.sfb[(r01_r0[(r2 - 2) as usize] + 1) as usize];
            lo.r1_end = h.sfb[r2 as usize];
            lo.tbl[0] = r01_t0[(r2 - 2) as usize];
            lo.tbl[1] = r01_t1[(r2 - 2) as usize];
            lo.tbl[2] = t2;
        }
    }
    best
}

/// Port of `fq_huff_bits_cached_nat()` (flame_quant.h:7964-8415):
/// cached twin of [`fq_huff_bits_ex`] plus the natural
/// `(count1, bigv)` written to `nat`; when no layout is wanted,
/// a count of `limit` or more may come back as `limit`.
#[allow(clippy::too_many_arguments)]
pub fn fq_huff_bits_cached_nat(
    gfc: &LameInternalFlags,
    gi: &GrInfo,
    hc: &mut FqHcache,
    mut lo: Option<&mut FqHlayout>,
    limit: i32,
    nat: &mut [i32; 2],
) -> i32 {
    let ix = &gi.quant.l3_enc;
    let sfb = &gfc.scalefac_band.l;
    let t = fq_tables();
    let mut i = Min(
        SAMPLES_PER_GRANULE as i32,
        ((gi.granule.max_nonzero_coeff + 2) >> 1) << 1,
    );
    let (count1, a1, a2);
    {
        let mut s_hi = SBMAX_l as i32 - 1;
        let mut c1_acc: u32 = 0;
        while s_hi >= 0 && sfb[s_hi as usize] >= i {
            s_hi -= 1;
        }
        while s_hi >= 0 && hc.bm[s_hi as usize] == 0 {
            i = sfb[s_hi as usize];
            s_hi -= 1;
        }
        while i > 1 {
            if ix[(i - 1) as usize] | ix[(i - 2) as usize] != 0 {
                break;
            }
            i -= 2;
        }
        count1 = i;
        // Fast band-guided count1 scan: find highest band with
        // bm > 1 in O(1)
        {
            let mut s_gt1 = s_hi;
            while s_gt1 >= 0 && hc.bm[s_gt1 as usize] <= 1 {
                s_gt1 -= 1;
            }
            let safe_lo = if s_gt1 >= 0 {
                sfb[(s_gt1 + 1) as usize]
            } else {
                0
            };
            // Above safe_lo, every line is guaranteed <= 1: skip
            // zero bands & batch 4 quads
            while i - 3 > safe_lo {
                while s_hi > s_gt1 && sfb[s_hi as usize] >= i {
                    s_hi -= 1;
                }
                if s_hi > s_gt1 && hc.bm[s_hi as usize] == 0 && i - sfb[s_hi as usize] >= 4 {
                    let nq_z = (i - sfb[s_hi as usize]) >> 2;
                    c1_acc += nq_z as u32 * t.fq_c1_pair[0];
                    i -= nq_z << 2;
                    continue;
                }
                {
                    let stop_b = if s_hi > s_gt1 {
                        sfb[s_hi as usize]
                    } else {
                        safe_lo
                    };
                    while i - 15 > stop_b {
                        let p3 = (ix[(i - 4) as usize] << 3)
                            | (ix[(i - 3) as usize] << 2)
                            | (ix[(i - 2) as usize] << 1)
                            | ix[(i - 1) as usize];
                        let p2 = (ix[(i - 8) as usize] << 3)
                            | (ix[(i - 7) as usize] << 2)
                            | (ix[(i - 6) as usize] << 1)
                            | ix[(i - 5) as usize];
                        let p1 = (ix[(i - 12) as usize] << 3)
                            | (ix[(i - 11) as usize] << 2)
                            | (ix[(i - 10) as usize] << 1)
                            | ix[(i - 9) as usize];
                        let p0 = (ix[(i - 16) as usize] << 3)
                            | (ix[(i - 15) as usize] << 2)
                            | (ix[(i - 14) as usize] << 1)
                            | ix[(i - 13) as usize];
                        c1_acc += t.fq_c1_pair[p3 as usize]
                            + t.fq_c1_pair[p2 as usize]
                            + t.fq_c1_pair[p1 as usize]
                            + t.fq_c1_pair[p0 as usize];
                        i -= 16;
                    }
                    while i - 3 > stop_b {
                        let p = (ix[(i - 4) as usize] << 3)
                            | (ix[(i - 3) as usize] << 2)
                            | (ix[(i - 2) as usize] << 1)
                            | ix[(i - 1) as usize];
                        c1_acc += t.fq_c1_pair[p as usize];
                        i -= 4;
                    }
                    if i - 3 > safe_lo && i - 4 < stop_b {
                        let p = (ix[(i - 4) as usize] << 3)
                            | (ix[(i - 3) as usize] << 2)
                            | (ix[(i - 2) as usize] << 1)
                            | ix[(i - 1) as usize];
                        c1_acc += t.fq_c1_pair[p as usize];
                        i -= 4;
                    }
                }
            }
            // Remaining quads inside band s_gt1 (may contain > 1)
            while i > 3 {
                let x4 = ix[(i - 4) as usize];
                let x3 = ix[(i - 3) as usize];
                let x2 = ix[(i - 2) as usize];
                let x1 = ix[(i - 1) as usize];
                if (x4 | x3 | x2 | x1) as u32 > 1 {
                    break;
                }
                c1_acc += t.fq_c1_pair[((x4 << 3) | (x3 << 2) | (x2 << 1) | x1) as usize];
                i -= 4;
            }
        }
        a1 = (c1_acc & 0xffff) as i32;
        a2 = (c1_acc >> 16) as i32;
    }
    let c1tbl = if a1 > a2 { 1 } else { 0 };
    let c1bits = if c1tbl != 0 { a2 } else { a1 };
    let bigv = i;
    nat[0] = count1;
    nat[1] = bigv;
    if bigv == 0 {
        if let Some(lo) = lo.as_deref_mut() {
            *lo = FqHlayout::default();
            lo.c1_end = count1;
            lo.c1tbl = c1tbl;
            lo.c1bits = c1bits;
        }
        return c1bits;
    }
    if lo.is_none()
        && c1bits >= limit
        && ((ix[(bigv - 2) as usize] | ix[(bigv - 1) as usize]) as u32 > 1
            || count1 + 2 > SAMPLES_PER_GRANULE as i32)
    {
        return limit;
    }

    let mut h = FqHctx {
        ix: &gi.quant.l3_enc[..],
        sfb: &gfc.scalefac_band.l[..],
        ..FqHctx::default()
    };
    h.tail_end = bigv;
    let mut s = 0;
    while s < SBMAX_l as i32 && sfb[(s + 1) as usize] <= bigv {
        h.m[s as usize] = hc.bm[s as usize];
        s += 1;
    }
    h.nfull = s;
    let nfull = h.nfull;
    let mut tmax = [0i32; SBMAX_l + 1];
    let mut mx = 0;
    for i in sfb[s as usize]..bigv {
        mx = if ix[i as usize] > mx {
            ix[i as usize]
        } else {
            mx
        };
    }
    tmax[s as usize] = mx;
    for s in (0..h.nfull).rev() {
        mx = if h.m[s as usize] > mx {
            h.m[s as usize]
        } else {
            mx
        };
        tmax[s as usize] = mx;
    }

    let r0c = gfc.sv_qnt.bv_scf[(bigv - 2) as usize] as i32;
    let r1c = gfc.sv_qnt.bv_scf[(bigv - 1) as usize] as i32;
    let a2 = sfb[(r0c + r1c + 2) as usize];
    let a1 = sfb[(r0c + 1) as usize];
    let mut bits = c1bits;
    {
        let (mut t0, mut t1, mut t2) = (0, 0, 0);
        if a2 < bigv {
            bits += fq_hrange_ct(
                &mut h,
                hc,
                r0c + r1c + 2,
                nfull,
                bigv,
                tmax[(r0c + r1c + 2) as usize],
                if lo.is_some() { Some(&mut t2) } else { None },
            );
        }
        if a1 >= bigv {
            bits += fq_hrange_ct(
                &mut h,
                hc,
                0,
                nfull,
                bigv,
                tmax[0],
                if lo.is_some() { Some(&mut t0) } else { None },
            );
        } else {
            let mx = fq_bmax(&h, 0, r0c + 1);
            bits += fq_hrange_ct(
                &mut h,
                hc,
                0,
                r0c + 1,
                a1,
                mx,
                if lo.is_some() { Some(&mut t0) } else { None },
            );
            if a2 >= bigv {
                bits += fq_hrange_ct(
                    &mut h,
                    hc,
                    r0c + 1,
                    nfull,
                    bigv,
                    tmax[(r0c + 1) as usize],
                    if lo.is_some() { Some(&mut t1) } else { None },
                );
            } else {
                let mx = fq_bmax(&h, r0c + 1, r0c + r1c + 2);
                bits += fq_hrange_ct(
                    &mut h,
                    hc,
                    r0c + 1,
                    r0c + r1c + 2,
                    a2,
                    mx,
                    if lo.is_some() { Some(&mut t1) } else { None },
                );
            }
        }
        if let Some(lo) = lo.as_deref_mut() {
            lo.bigv = bigv;
            lo.c1_end = count1;
            lo.c1tbl = c1tbl;
            lo.c1bits = c1bits;
            lo.r0c = r0c;
            lo.r1c = r1c;
            lo.r0_end = a1;
            lo.r1_end = a2;
            lo.tbl[0] = t0;
            lo.tbl[1] = t1;
            lo.tbl[2] = t2;
        }
    }
    let mut best = if lo.is_none() && limit < bits {
        limit
    } else {
        bits
    };

    // Fast exact r2-lower-bound pruned search when count1+2
    // cannot trigger (~90% of calls)
    if (ix[(bigv - 2) as usize] | ix[(bigv - 1) as usize]) as u32 > 1
        || count1 + 2 > SAMPLES_PER_GRANULE as i32
    {
        let mut r2_hi = 1;
        let mut best_r0 = -1;
        let mut best_r1 = -1;
        let mut r2bits = [0i32; SBMAX_l + 1];
        let mut r2min = [0i32; SBMAX_l + 1];
        while r2_hi + 1 < (SBMAX_l + 1) as i32 && sfb[(r2_hi + 1) as usize] < bigv {
            r2_hi += 1;
        }
        if r2_hi >= 2 {
            for r2 in 2..=r2_hi {
                r2bits[r2 as usize] =
                    fq_hrange_ct(&mut h, hc, r2, nfull, bigv, tmax[r2 as usize], None);
            }
            r2min[r2_hi as usize] = r2bits[r2_hi as usize];
            for r2 in (2..r2_hi).rev() {
                r2min[r2 as usize] = if r2bits[r2 as usize] < r2min[(r2 + 1) as usize] {
                    r2bits[r2 as usize]
                } else {
                    r2min[(r2 + 1) as usize]
                };
            }
            if tmax[0] <= 15 {
                let mut h_cls = [0i8; SBMAX_l];
                let mut cmask = 0;
                let mut best_nc = best - c1bits;
                for s in 0..r2_hi {
                    let mv = h.m[s as usize];
                    let cl = if mv != 0 {
                        t.fq_hclass[mv as usize] as i32
                    } else {
                        -1
                    };
                    h_cls[s as usize] = cl as i8;
                    if cl >= 0 {
                        cmask |= 1 << cl;
                    }
                }
                for cc_f in 0..6 {
                    if (cmask >> cc_f) & 1 != 0 && (h.have >> cc_f) & 1 == 0 {
                        fq_hfill_cached(&mut h, hc, cc_f);
                    }
                }
                {
                    let mut c0 = -1;
                    let r0_end_v = Min(REGION0_COUNT_LIMIT, r2_hi - 1);
                    for r0 in 0..r0_end_v {
                        let mut c1 = -1;
                        if h_cls[r0 as usize] as i32 > c0 {
                            c0 = h_cls[r0 as usize] as i32;
                        }
                        let r0bits = if c0 < 0 {
                            0
                        } else {
                            let acc0 = h.ps[c0 as usize][(r0 + 1) as usize];
                            let mut b0 = (acc0 & FQ_HMASK) as i32;
                            let b1 = ((acc0 >> 21) & FQ_HMASK) as i32;
                            let b2 = (acc0 >> 42) as i32;
                            if b1 < b0 {
                                b0 = b1;
                            }
                            if b2 < b0 {
                                b0 = b2;
                            }
                            b0
                        };
                        if r0bits + r2min[r2_hi as usize] >= best_nc {
                            break;
                        }
                        let mut r2_lim = r0 + REGION1_COUNT_LIMIT + 1;
                        if r2_lim > r2_hi {
                            r2_lim = r2_hi;
                        }
                        let mut r1_cap = best_nc - r0bits - r2min[r2_lim as usize];
                        if r1_cap <= 0 {
                            continue;
                        }
                        let r1_end_v = r2_lim - r0 - 1;
                        for r1 in 0..r1_end_v {
                            let r2c = r0 + r1 + 2;
                            if h_cls[(r0 + r1 + 1) as usize] as i32 > c1 {
                                c1 = h_cls[(r0 + r1 + 1) as usize] as i32;
                            }
                            let r1bits = if c1 < 0 {
                                0
                            } else {
                                let acc1 = h.ps[c1 as usize][r2c as usize]
                                    - h.ps[c1 as usize][(r0 + 1) as usize];
                                let mut b0 = (acc1 & FQ_HMASK) as i32;
                                let b1 = ((acc1 >> 21) & FQ_HMASK) as i32;
                                let b2 = (acc1 >> 42) as i32;
                                if b1 < b0 {
                                    b0 = b1;
                                }
                                if b2 < b0 {
                                    b0 = b2;
                                }
                                b0
                            };
                            if r1bits >= r1_cap {
                                break;
                            }
                            let tot_nc = r0bits + r1bits + r2bits[r2c as usize];
                            if tot_nc < best_nc {
                                best_nc = tot_nc;
                                best = tot_nc + c1bits;
                                best_r0 = r0;
                                best_r1 = r1;
                                r1_cap = best_nc - r0bits - r2min[r2_lim as usize];
                            }
                        }
                    }
                }
            } else {
                let mut mx = 0;
                for r0 in 0..REGION0_COUNT_LIMIT {
                    let mut mx1 = 0;
                    if r0 + 2 > r2_hi {
                        break;
                    }
                    mx = if h.m[r0 as usize] > mx {
                        h.m[r0 as usize]
                    } else {
                        mx
                    };
                    let r0bits = fq_hrange_whole_fast(&mut h, hc, 0, r0 + 1, mx);
                    if r0bits + c1bits + r2min[r2_hi as usize] >= best {
                        break;
                    }
                    let mut r2_lim = r0 + REGION1_COUNT_LIMIT + 1;
                    if r2_lim > r2_hi {
                        r2_lim = r2_hi;
                    }
                    if r0bits + c1bits + r2min[r2_lim as usize] >= best {
                        continue;
                    }
                    for r1 in 0..REGION1_COUNT_LIMIT {
                        let r2c = r0 + r1 + 2;
                        if r2c > r2_hi {
                            break;
                        }
                        mx1 = if h.m[(r0 + r1 + 1) as usize] > mx1 {
                            h.m[(r0 + r1 + 1) as usize]
                        } else {
                            mx1
                        };
                        let r1bits = fq_hrange_whole_fast(&mut h, hc, r0 + 1, r2c, mx1);
                        if r0bits + r1bits + c1bits + r2min[r2_lim as usize] >= best {
                            break;
                        }
                        let tot = r0bits + r1bits + r2bits[r2c as usize] + c1bits;
                        if tot < best {
                            best = tot;
                            best_r0 = r0;
                            best_r1 = r1;
                        }
                    }
                }
            }
            if lo.is_some() && best_r0 >= 0 {
                let (mut t0, mut t1, mut t2) = (0, 0, 0);
                let (mut mx0_w, mut mx1_w) = (0, 0);
                let r2_w = best_r0 + best_r1 + 2;
                for s in 0..best_r0 + 1 {
                    mx0_w = if h.m[s as usize] > mx0_w {
                        h.m[s as usize]
                    } else {
                        mx0_w
                    };
                }
                for s in best_r0 + 1..r2_w {
                    mx1_w = if h.m[s as usize] > mx1_w {
                        h.m[s as usize]
                    } else {
                        mx1_w
                    };
                }
                fq_hrange_ct(
                    &mut h,
                    hc,
                    0,
                    best_r0 + 1,
                    sfb[(best_r0 + 1) as usize],
                    mx0_w,
                    Some(&mut t0),
                );
                fq_hrange_ct(
                    &mut h,
                    hc,
                    best_r0 + 1,
                    r2_w,
                    sfb[r2_w as usize],
                    mx1_w,
                    Some(&mut t1),
                );
                fq_hrange_ct(
                    &mut h,
                    hc,
                    r2_w,
                    nfull,
                    bigv,
                    tmax[r2_w as usize],
                    Some(&mut t2),
                );
                if let Some(lo) = lo.as_deref_mut() {
                    lo.bigv = bigv;
                    lo.c1_end = count1;
                    lo.c1tbl = c1tbl;
                    lo.c1bits = c1bits;
                    lo.r0c = best_r0;
                    lo.r1c = best_r1;
                    lo.r0_end = sfb[(best_r0 + 1) as usize];
                    lo.r1_end = sfb[r2_w as usize];
                    lo.tbl[0] = t0;
                    lo.tbl[1] = t1;
                    lo.tbl[2] = t2;
                }
            }
        }
        return best;
    }

    {
        let mut i2 = count1 + 2;
        let mut a1_2 = 0;
        let mut a2_2 = 0;
        let mut r2_hi = 1;
        let mut nfull2 = 0;
        let mut mx2 = 0;
        let mut tmax2 = [0i32; SBMAX_l + 1];
        let mut r2c_min = [0i32; SBMAX_l + 1];
        let mut r2min = [0i32; SBMAX_l + 1];
        let mut r2_use2 = [0u8; SBMAX_l + 1];
        let mut best_r0 = -1;
        let mut best_r1 = -1;
        let mut best_use2 = 0;
        while i2 > bigv {
            let p = ((ix[(i2 - 4) as usize] * 2 + ix[(i2 - 3) as usize]) * 2
                + ix[(i2 - 2) as usize])
                * 2
                + ix[(i2 - 1) as usize];
            a1_2 += t32l[p as usize] as i32;
            a2_2 += t33l[p as usize] as i32;
            i2 -= 4;
        }
        let c1t2 = if a1_2 > a2_2 { 1 } else { 0 };
        let c1bits2 = if c1t2 != 0 { a2_2 } else { a1_2 };
        while r2_hi + 1 < (SBMAX_l + 1) as i32 && sfb[(r2_hi + 1) as usize] < bigv {
            r2_hi += 1;
        }
        if r2_hi >= 2 {
            while nfull2 < h.nfull && sfb[(nfull2 + 1) as usize] <= i2 {
                nfull2 += 1;
            }
            for i in sfb[nfull2 as usize]..i2 {
                mx2 = if ix[i as usize] > mx2 {
                    ix[i as usize]
                } else {
                    mx2
                };
            }
            tmax2[nfull2 as usize] = mx2;
            for r2 in (0..nfull2).rev() {
                mx2 = if h.m[r2 as usize] > mx2 {
                    h.m[r2 as usize]
                } else {
                    mx2
                };
                tmax2[r2 as usize] = mx2;
            }
            for r2 in 2..=r2_hi {
                let b_v1 =
                    c1bits + fq_hrange_ct(&mut h, hc, r2, nfull, bigv, tmax[r2 as usize], None);
                let mut b_v2 = LARGE_BITS;
                if sfb[r2 as usize] < i2 {
                    b_v2 = c1bits2
                        + fq_hrange_ct(&mut h, hc, r2, nfull2, i2, tmax2[r2 as usize], None);
                }
                if b_v2 < b_v1 {
                    r2c_min[r2 as usize] = b_v2;
                    r2_use2[r2 as usize] = 1;
                } else {
                    r2c_min[r2 as usize] = b_v1;
                    r2_use2[r2 as usize] = 0;
                }
            }
            r2min[r2_hi as usize] = r2c_min[r2_hi as usize];
            for r2 in (2..r2_hi).rev() {
                r2min[r2 as usize] = if r2c_min[r2 as usize] < r2min[(r2 + 1) as usize] {
                    r2c_min[r2 as usize]
                } else {
                    r2min[(r2 + 1) as usize]
                };
            }
            if tmax[0] <= 15 {
                let mut h_cls = [0i8; SBMAX_l];
                let mut cmask = 0;
                for s in 0..r2_hi {
                    let mv = h.m[s as usize];
                    let cl = if mv != 0 {
                        t.fq_hclass[mv as usize] as i32
                    } else {
                        -1
                    };
                    h_cls[s as usize] = cl as i8;
                    if cl >= 0 {
                        cmask |= 1 << cl;
                    }
                }
                for cc_f in 0..6 {
                    if (cmask >> cc_f) & 1 != 0 && (h.have >> cc_f) & 1 == 0 {
                        fq_hfill_cached(&mut h, hc, cc_f);
                    }
                }
                {
                    let mut c0 = -1;
                    let r0_end_v = Min(REGION0_COUNT_LIMIT, r2_hi - 1);
                    for r0 in 0..r0_end_v {
                        let mut c1 = -1;
                        if h_cls[r0 as usize] as i32 > c0 {
                            c0 = h_cls[r0 as usize] as i32;
                        }
                        let r0bits = if c0 < 0 {
                            0
                        } else {
                            let acc0 = h.ps[c0 as usize][(r0 + 1) as usize];
                            let mut b0 = (acc0 & FQ_HMASK) as i32;
                            let b1 = ((acc0 >> 21) & FQ_HMASK) as i32;
                            let b2 = (acc0 >> 42) as i32;
                            if b1 < b0 {
                                b0 = b1;
                            }
                            if b2 < b0 {
                                b0 = b2;
                            }
                            b0
                        };
                        if r0bits + r2min[r2_hi as usize] >= best {
                            break;
                        }
                        let mut r2_lim = r0 + REGION1_COUNT_LIMIT + 1;
                        if r2_lim > r2_hi {
                            r2_lim = r2_hi;
                        }
                        let mut r1_cap = best - r0bits - r2min[r2_lim as usize];
                        if r1_cap <= 0 {
                            continue;
                        }
                        let r1_end_v = r2_lim - r0 - 1;
                        for r1 in 0..r1_end_v {
                            let r2c = r0 + r1 + 2;
                            if h_cls[(r0 + r1 + 1) as usize] as i32 > c1 {
                                c1 = h_cls[(r0 + r1 + 1) as usize] as i32;
                            }
                            let r1bits = if c1 < 0 {
                                0
                            } else {
                                let acc1 = h.ps[c1 as usize][r2c as usize]
                                    - h.ps[c1 as usize][(r0 + 1) as usize];
                                let mut b0 = (acc1 & FQ_HMASK) as i32;
                                let b1 = ((acc1 >> 21) & FQ_HMASK) as i32;
                                let b2 = (acc1 >> 42) as i32;
                                if b1 < b0 {
                                    b0 = b1;
                                }
                                if b2 < b0 {
                                    b0 = b2;
                                }
                                b0
                            };
                            if r1bits >= r1_cap {
                                break;
                            }
                            let tot = r0bits + r1bits + r2c_min[r2c as usize];
                            if tot < best {
                                best = tot;
                                best_r0 = r0;
                                best_r1 = r1;
                                best_use2 = r2_use2[r2c as usize] as i32;
                                r1_cap = best - r0bits - r2min[r2_lim as usize];
                            }
                        }
                    }
                }
            } else {
                let mut mx = 0;
                for r0 in 0..REGION0_COUNT_LIMIT {
                    let mut mx1 = 0;
                    if r0 + 2 > r2_hi {
                        break;
                    }
                    mx = if h.m[r0 as usize] > mx {
                        h.m[r0 as usize]
                    } else {
                        mx
                    };
                    let r0bits = fq_hrange_whole_fast(&mut h, hc, 0, r0 + 1, mx);
                    if r0bits + r2min[r2_hi as usize] >= best {
                        break;
                    }
                    let mut r2_lim = r0 + REGION1_COUNT_LIMIT + 1;
                    if r2_lim > r2_hi {
                        r2_lim = r2_hi;
                    }
                    if r0bits + r2min[r2_lim as usize] >= best {
                        continue;
                    }
                    for r1 in 0..REGION1_COUNT_LIMIT {
                        let r2c = r0 + r1 + 2;
                        if r2c > r2_hi {
                            break;
                        }
                        mx1 = if h.m[(r0 + r1 + 1) as usize] > mx1 {
                            h.m[(r0 + r1 + 1) as usize]
                        } else {
                            mx1
                        };
                        let r1bits = fq_hrange_whole_fast(&mut h, hc, r0 + 1, r2c, mx1);
                        if r0bits + r1bits + r2min[r2_lim as usize] >= best {
                            break;
                        }
                        let tot = r0bits + r1bits + r2c_min[r2c as usize];
                        if tot < best {
                            best = tot;
                            best_r0 = r0;
                            best_r1 = r1;
                            best_use2 = r2_use2[r2c as usize] as i32;
                        }
                    }
                }
            }
            if lo.is_some() && best_r0 >= 0 {
                let (mut t0, mut t1, mut t2) = (0, 0, 0);
                let (mut mx0_w, mut mx1_w) = (0, 0);
                let r2_w = best_r0 + best_r1 + 2;
                for s in 0..best_r0 + 1 {
                    mx0_w = if h.m[s as usize] > mx0_w {
                        h.m[s as usize]
                    } else {
                        mx0_w
                    };
                }
                for s in best_r0 + 1..r2_w {
                    mx1_w = if h.m[s as usize] > mx1_w {
                        h.m[s as usize]
                    } else {
                        mx1_w
                    };
                }
                fq_hrange_ct(
                    &mut h,
                    hc,
                    0,
                    best_r0 + 1,
                    sfb[(best_r0 + 1) as usize],
                    mx0_w,
                    Some(&mut t0),
                );
                fq_hrange_ct(
                    &mut h,
                    hc,
                    best_r0 + 1,
                    r2_w,
                    sfb[r2_w as usize],
                    mx1_w,
                    Some(&mut t1),
                );
                if best_use2 != 0 {
                    fq_hrange_ct(
                        &mut h,
                        hc,
                        r2_w,
                        nfull2,
                        i2,
                        tmax2[r2_w as usize],
                        Some(&mut t2),
                    );
                    if let Some(lo) = lo.as_deref_mut() {
                        lo.bigv = i2;
                        lo.c1_end = count1 + 2;
                        lo.c1tbl = c1t2;
                        lo.c1bits = c1bits2;
                    }
                } else {
                    fq_hrange_ct(
                        &mut h,
                        hc,
                        r2_w,
                        nfull,
                        bigv,
                        tmax[r2_w as usize],
                        Some(&mut t2),
                    );
                    if let Some(lo) = lo.as_deref_mut() {
                        lo.bigv = bigv;
                        lo.c1_end = count1;
                        lo.c1tbl = c1tbl;
                        lo.c1bits = c1bits;
                    }
                }
                if let Some(lo) = lo.as_deref_mut() {
                    lo.r0c = best_r0;
                    lo.r1c = best_r1;
                    lo.r0_end = sfb[(best_r0 + 1) as usize];
                    lo.r1_end = sfb[r2_w as usize];
                    lo.tbl[0] = t0;
                    lo.tbl[1] = t1;
                    lo.tbl[2] = t2;
                }
            }
        }
        best
    }
}

/// Port of `fq_huff_bits_cached_lim()` (flame_quant.h:8420-8425):
/// as [`fq_huff_bits_ex`]; when no layout is wanted, a count of
/// `limit` or more may come back as `limit`.
pub fn fq_huff_bits_cached_lim(
    gfc: &LameInternalFlags,
    gi: &GrInfo,
    hc: &mut FqHcache,
    lo: Option<&mut FqHlayout>,
    limit: i32,
) -> i32 {
    let mut nat = [0i32; 2];
    let mut lo = lo;
    let bits = fq_huff_bits_cached_nat(gfc, gi, hc, lo.as_deref_mut(), limit, &mut nat);
    fq_zrun_try(gfc, gi, Some(&*hc), lo, nat[0], nat[1], bits)
}

/// Port of `fq_huff_bits_cached()` (flame_quant.h:8428-8431):
/// [`fq_huff_bits_cached_lim`] with no effective limit.
pub fn fq_huff_bits_cached(
    gfc: &LameInternalFlags,
    gi: &GrInfo,
    hc: &mut FqHcache,
    lo: Option<&mut FqHlayout>,
) -> i32 {
    fq_huff_bits_cached_lim(gfc, gi, hc, lo, LARGE_BITS)
}

/// Port of `fq_max_win_huff_bits()` (flame_quant.h:8435-8455):
/// exact maximum Huffman bits of unit (gr, ch) that can strictly
/// improve `J = D + Vfut[r]`; -1 if impossible. `vfut` is C
/// `Vfut` (the plan values after the frame).
#[allow(clippy::too_many_arguments)]
pub fn fq_max_win_huff_bits(
    vfut: &[f32],
    r0: i32,
    rcap: i32,
    mean_bits: i32,
    cur_v: f32,
    d_dp: f32,
    cur_bits: i32,
    u_bits: i32,
    part2_len: i32,
) -> i32 {
    let v_thresh = cur_v - d_dp - 1e-6f32;
    let mut lo = 0;
    let mut hi = rcap;
    if vfut[rcap as usize] >= v_thresh {
        return -1;
    }
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if vfut[mid as usize] < v_thresh {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let r_min = lo;
    let max_tot = mean_bits - 8 * (r_min - r0);
    let mut max_nh = max_tot - (cur_bits - u_bits) - part2_len;
    if max_nh > MAX_BITS_PER_CHANNEL - part2_len {
        max_nh = MAX_BITS_PER_CHANNEL - part2_len;
    }
    max_nh
}

/// Port of `fq_huff_fixed_region_b()` (flame_quant.h:8458-8510):
/// bits of bands `s0..s1-1` plus lines up to `end` under the
/// best table for their maximum, with band `mod_b` taken at
/// maximum `mod_mx` and its current lines in `ix` (its saved
/// lines, `saved_ix_b`, seed the cache fill for that band).
#[allow(clippy::too_many_arguments)]
pub fn fq_huff_fixed_region_b(
    hc: &mut FqHcache,
    ix: &[i32],
    sfb: &[i32],
    s0: i32,
    s1: i32,
    end: i32,
    mod_b: i32,
    mod_mx: i32,
    saved_ix_b: &[i32],
) -> i32 {
    let t = fq_tables();
    let mut mx = 0;
    let mut acc: u64 = 0;
    for s in s0..s1 {
        let mb = if s == mod_b {
            mod_mx
        } else {
            hc.bm[s as usize]
        };
        if mb > mx {
            mx = mb;
        }
    }
    for i in sfb[s1 as usize]..end {
        if ix[i as usize] > mx {
            mx = ix[i as usize];
        }
    }
    if mx == 0 {
        return 0;
    }
    let c = if mx > 15 {
        6
    } else {
        t.fq_hclass[mx as usize] as i32
    };
    if (hc.have_cls >> c) & 1 == 0 {
        for s in 0..SBMAX_l as i32 {
            let bm = hc.bm[s as usize];
            let nw = sfb[(s + 1) as usize] - sfb[s as usize];
            if bm == 0 {
                hc.bacc[c as usize][s as usize] = fq_hpairs_zero(nw, c);
            } else if s == mod_b {
                hc.bacc[c as usize][s as usize] = if c == 6 || bm <= t.fq_hcmax[c as usize] {
                    fq_hpairs(saved_ix_b, 0, nw, c)
                } else {
                    0
                };
            } else {
                hc.bacc[c as usize][s as usize] = if c == 6 || bm <= t.fq_hcmax[c as usize] {
                    fq_hpairs(ix, sfb[s as usize], sfb[(s + 1) as usize], c)
                } else {
                    0
                };
            }
        }
        hc.have_cls |= 1 << c;
    }
    for s in s0..s1 {
        if s == mod_b {
            acc += if mod_mx == 0 {
                fq_hpairs_zero(sfb[(s + 1) as usize] - sfb[s as usize], c)
            } else {
                fq_hpairs(ix, sfb[s as usize], sfb[(s + 1) as usize], c)
            };
        } else {
            acc += hc.bacc[c as usize][s as usize];
        }
    }
    if end > sfb[s1 as usize] {
        acc += fq_hpairs(ix, sfb[s1 as usize], end, c);
    }
    if c < 6 {
        let mut bits = (acc & FQ_HMASK) as i32;
        let b1 = ((acc >> 21) & FQ_HMASK) as i32;
        let b2 = (acc >> 42) as i32;
        bits = if b1 < bits { b1 } else { bits };
        bits = if b2 < bits { b2 } else { bits };
        bits
    } else {
        let lin = mx - 15;
        let n = (acc >> 42) as i32;
        let (t1, t2) = fq_esc_tables(lin);
        let b1 = (acc & FQ_HMASK) as i32 + n * ht[t1 as usize].xlen as i32;
        let b2 = ((acc >> 21) & FQ_HMASK) as i32 + n * ht[t2 as usize].xlen as i32;
        if b1 > b2 {
            b2
        } else {
            b1
        }
    }
}

/// Port of `fq_huff_fixed_bits_b()` (flame_quant.h:8513-8536):
/// the count of layout `lo` with band `mod_b` modified (maximum
/// `mod_mx`, saved lines `saved_ix_b`); regions and count1 stay
/// as in `lo`.
pub fn fq_huff_fixed_bits_b(
    hc: &mut FqHcache,
    ix: &[i32],
    sfb: &[i32],
    lo: &FqHlayout,
    mod_b: i32,
    mod_mx: i32,
    saved_ix_b: &[i32],
) -> i32 {
    let bigv = lo.bigv;
    let mut nfull = 0;
    let mut bits = lo.c1bits;
    let s1 = lo.r0c + 1;
    let s2 = lo.r0c + lo.r1c + 2;
    if bigv == 0 {
        return bits;
    }
    while nfull < SBMAX_l as i32 && sfb[(nfull + 1) as usize] <= bigv {
        nfull += 1;
    }
    if lo.r0_end >= bigv {
        bits += fq_huff_fixed_region_b(hc, ix, sfb, 0, nfull, bigv, mod_b, mod_mx, saved_ix_b);
    } else {
        bits += fq_huff_fixed_region_b(hc, ix, sfb, 0, s1, lo.r0_end, mod_b, mod_mx, saved_ix_b);
        if lo.r1_end >= bigv {
            bits += fq_huff_fixed_region_b(hc, ix, sfb, s1, nfull, bigv, mod_b, mod_mx, saved_ix_b);
        } else {
            bits +=
                fq_huff_fixed_region_b(hc, ix, sfb, s1, s2, lo.r1_end, mod_b, mod_mx, saved_ix_b);
            bits += fq_huff_fixed_region_b(hc, ix, sfb, s2, nfull, bigv, mod_b, mod_mx, saved_ix_b);
        }
    }
    bits
}

/// Port of `fq_huff_final()` (flame_quant.h:8540-8568): the full
/// count, with the tables and regions that the bitstream needs,
/// written into `gi.huffman`. Long blocks under best-Huffman use
/// the exact counter; everything else falls back to LAME's
/// `noquant_count_bits`/`best_huffman_divide`.
pub fn fq_huff_final(gfc: &LameInternalFlags, gi: &mut GrInfo) {
    if gfc.cfg.use_best_huffman == 1 && gi.granule.block_type == NORM_TYPE {
        let mut lo = FqHlayout::default();
        let bits = fq_huff_bits_ex(gfc, gi, Some(&mut lo));
        gi.huffman.big_values = lo.bigv;
        gi.huffman.count1 = lo.c1_end;
        gi.huffman.count1table_select = lo.c1tbl;
        gi.huffman.count1bits = lo.c1bits;
        gi.huffman.region0_count = lo.r0c;
        gi.huffman.region1_count = lo.r1c;
        gi.huffman.table_select[0] = lo.tbl[0];
        gi.huffman.table_select[1] = lo.tbl[1];
        gi.huffman.table_select[2] = lo.tbl[2];
        gi.huffman.part2_3_length = bits;
        return;
    }
    // the tables of regions that are not used are written too:
    // keep them from depending on what was counted before
    gi.huffman.table_select = [0; 3];
    gi.huffman.region0_count = 0;
    gi.huffman.region1_count = 0;
    gi.huffman.part2_3_length = noquant_count_bits(gfc, gi, None);
    if gfc.cfg.use_best_huffman == 1 {
        best_huffman_divide(gfc, gi);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Deterministic pseudo-random values in [0, maxv].
    fn synth_ix(n: usize, maxv: i32, seed: u32) -> Vec<i32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state % (maxv as u32 + 1)) as i32
            })
            .collect()
    }

    // MPEG-1 44.1 kHz long-block band edges (sfBandIndex row).
    fn sfb_l() -> [i32; SBMAX_l + 1] {
        [
            0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 330,
            396, 576,
        ]
    }

    #[test]
    fn max_i32_matches_brute_force() {
        assert_eq!(fq_max_i32(&[], 0), 0);
        assert_eq!(fq_max_i32(&[-3, -1], 2), 0);
        let ix = synth_ix(576, 300, 7);
        let want = ix.iter().copied().max().unwrap_or(0).max(0);
        assert_eq!(fq_max_i32(&ix, 576), want);
        assert_eq!(
            fq_max_i32(&ix, 100),
            ix[..100].iter().copied().max().unwrap_or(0)
        );
    }

    #[test]
    fn hpairs_zero_is_zero_pairs() {
        let zeros = [0i32; 64];
        for c in 0..7 {
            assert_eq!(fq_hpairs_zero(64, c), fq_hpairs(&zeros, 0, 64, c));
            assert_eq!(fq_hpairs_zero(0, c), 0);
            assert_eq!(fq_hpairs_zero(2, c), fq_hpairs(&zeros, 0, 2, c));
        }
    }

    #[test]
    fn hpairs_unpacks_to_table_code_lengths() {
        // For each class, the three packed fields are the sums of
        // the class's tables' hlen over the pairs (brute force
        // straight from ht, independent of fq_hpack's packing).
        const FIRST: [usize; 6] = [1, 2, 5, 7, 10, 13];
        const COUNT: [usize; 6] = [1, 2, 2, 3, 3, 3];
        let t = fq_tables();
        for c in 0..6usize {
            let maxv = t.fq_hcmax[c];
            let ix = synth_ix(128, maxv, 100 + c as u32);
            let acc = fq_hpairs(&ix, 0, 128, c as i32);
            for tt in 0..3usize {
                let tab = FIRST[c] + tt.min(COUNT[c] - 1);
                // fq_hpack indexes every table of the class
                // with the first table's xlen (flame_quant.h:1002).
                let xlen = ht[FIRST[c]].xlen as i32;
                let mut want = 0i32;
                for i in (0..128).step_by(2) {
                    want += ht[tab].hlen[(ix[i] * xlen + ix[i + 1]) as usize] as i32;
                }
                assert_eq!(
                    ((acc >> (21 * tt)) & FQ_HMASK) as i32,
                    want,
                    "class {c} table {tt}"
                );
            }
            // Subrange equals the same pairs counted alone.
            assert_eq!(
                fq_hpairs(&ix, 16, 64, c as i32),
                fq_hpairs(&ix[16..64], 0, 48, c as i32)
            );
        }
    }

    #[test]
    fn hpairs_escape_class_clips_and_counts() {
        let ix = synth_ix(128, 900, 55);
        let acc = fq_hpairs(&ix, 0, 128, 6);
        let (mut b16, mut b24, mut nesc) = (0i32, 0i32, 0i32);
        for i in (0..128).step_by(2) {
            let (mut x, mut y) = (ix[i], ix[i + 1]);
            if x >= 15 {
                x = 15;
                nesc += 1;
            }
            if y >= 15 {
                y = 15;
                nesc += 1;
            }
            b16 += ht[16].hlen[(x * 16 + y) as usize] as i32;
            b24 += ht[24].hlen[(x * 16 + y) as usize] as i32;
        }
        assert_eq!((acc & FQ_HMASK) as i32, b16);
        assert_eq!(((acc >> 21) & FQ_HMASK) as i32, b24);
        assert_eq!((acc >> 42) as i32, nesc);
    }

    // Brute-force best table bits for pairs ix[a..b] whose maximum
    // is mx, over the same candidate tables the C class system
    // considers, summed straight from ht (independent of the
    // fq_hpack/fq_hesc packing and prefix sums).
    fn brute_range_bits(ix: &[i32], a: usize, b: usize, mx: i32) -> i32 {
        if mx == 0 {
            return 0;
        }
        let t = fq_tables();
        let mut best = i32::MAX;
        if mx <= 15 {
            const FIRST: [usize; 6] = [1, 2, 5, 7, 10, 13];
            const COUNT: [usize; 6] = [1, 2, 2, 3, 3, 3];
            let c = t.fq_hclass[mx as usize] as usize;
            let xlen = ht[FIRST[c]].xlen as i32;
            for tt in 0..COUNT[c] {
                let tab = FIRST[c] + tt;
                let mut bits = 0i32;
                for i in (a..b).step_by(2) {
                    bits += ht[tab].hlen[(ix[i] * xlen + ix[i + 1]) as usize] as i32;
                }
                best = best.min(bits);
            }
        } else {
            // Every escape table whose linbits cover mx - 15; the
            // cheapest in each family is the smallest such table,
            // which is what fq_esc_tables picks.
            for tab in 16..32usize {
                if ht[tab].linmax as i32 <= mx - 15 {
                    continue;
                }
                let xlen = ht[tab].xlen as i32;
                let mut bits = 0i32;
                for i in (a..b).step_by(2) {
                    let (mut x, mut y) = (ix[i], ix[i + 1]);
                    if x >= 15 {
                        bits += xlen;
                        x = 15;
                    }
                    if y >= 15 {
                        bits += xlen;
                        y = 15;
                    }
                    bits += ht[tab].hlen[(x * 16 + y) as usize] as i32;
                }
                best = best.min(bits);
            }
        }
        best
    }

    #[test]
    fn hrange_matches_brute_force() {
        let sfb = sfb_l();
        for (maxv, seed) in [(1, 3u32), (7, 5), (15, 9), (120, 11), (2000, 13)] {
            // Decaying magnitudes, like a real granule.
            let mut ix = synth_ix(576, maxv, seed);
            for (i, v) in ix.iter_mut().enumerate() {
                *v = *v * (576 - i as i32) / 576;
            }
            let mut h = FqHctx {
                ix: &ix,
                sfb: &sfb,
                ..FqHctx::default()
            };
            h.nfull = SBMAX_l as i32;
            h.tail_end = 576;
            for s in 0..SBMAX_l {
                h.m[s] = fq_max_i32(&ix[sfb[s] as usize..], sfb[s + 1] - sfb[s]);
            }
            for (s0, s1) in [(0, 22), (0, 8), (3, 12), (8, 22), (20, 22), (0, 1)] {
                let mx = fq_bmax(&h, s0, s1);
                let mut tbl = -1;
                let bits = fq_hrange_t(&mut h, s0, s1, sfb[s1 as usize], mx, Some(&mut tbl));
                let want = brute_range_bits(
                    &ix,
                    sfb[s0 as usize] as usize,
                    sfb[s1 as usize] as usize,
                    mx,
                );
                assert_eq!(bits, want, "maxv {maxv} bands {s0}..{s1} mx {mx}");
                if mx == 0 {
                    assert_eq!(tbl, 0);
                }
            }
            // Whole-band fast path agrees with the table path.
            let mx = fq_bmax(&h, 0, 22);
            assert_eq!(
                fq_hrange_whole_ex(&mut h, 0, 22, mx),
                fq_hrange(&mut h, 0, 22, 576, mx)
            );
        }
    }

    #[test]
    fn hcache_paths_match_uncached() {
        let sfb = sfb_l();
        let mut ix = synth_ix(576, 400, 21);
        for (i, v) in ix.iter_mut().enumerate() {
            *v = *v * (576 - i as i32) / 576;
        }
        let mut hc = FqHcache::default();
        fq_hcache_init(&mut hc, &ix, &sfb);
        for s in 0..SBMAX_l {
            assert_eq!(
                hc.bm[s],
                fq_max_i32(&ix[sfb[s] as usize..], sfb[s + 1] - sfb[s])
            );
        }
        fn mk<'a>(ix: &'a [i32], sfb: &'a [i32; SBMAX_l + 1], bm: [i32; SBMAX_l]) -> FqHctx<'a> {
            let mut h = FqHctx {
                ix,
                sfb,
                ..FqHctx::default()
            };
            h.nfull = SBMAX_l as i32;
            h.tail_end = 576;
            h.m = bm;
            h
        }
        let mut h1 = mk(&ix, &sfb, hc.bm);
        let mut h2 = mk(&ix, &sfb, hc.bm);
        for (s0, s1) in [(0, 22), (0, 8), (5, 17), (17, 22)] {
            let mx = fq_bmax(&h1, s0, s1);
            assert_eq!(
                fq_hrange_ct(&mut h2, &mut hc, s0, s1, sfb[s1 as usize], mx, None),
                fq_hrange(&mut h1, s0, s1, sfb[s1 as usize], mx)
            );
            assert_eq!(
                fq_hrange_whole_fast(&mut h2, &mut hc, s0, s1, mx),
                fq_hrange_whole_ex(&mut h1, s0, s1, mx)
            );
        }
        // Mutate one band, update the cache, counts still agree
        // with a from-scratch context over the new lines.
        for v in &mut ix[sfb[6] as usize..sfb[7] as usize] {
            *v = 3;
        }
        fq_hcache_update_band(&mut hc, &ix, &sfb, 6);
        assert_eq!(hc.bm[6], 3);
        let mut h2 = mk(&ix, &sfb, hc.bm);
        let mut h3 = mk(&ix, &sfb, hc.bm);
        let mx = fq_bmax(&h3, 0, 22);
        assert_eq!(
            fq_hrange_ct(&mut h2, &mut hc, 0, 22, 576, mx, None),
            fq_hrange(&mut h3, 0, 22, 576, mx)
        );
    }

    #[test]
    fn max_win_huff_bits_binary_search() {
        // Vfut decreasing in r: threshold crossing at r = 40.
        let vfut: Vec<f32> = (0..512).map(|r| 100.0 - r as f32).collect();
        // cur_V - d_dp = 60 -> need Vfut[r] < 60 - eps -> r >= 41
        // (Vfut[40] = 60 is not < 59.999999).
        let got = fq_max_win_huff_bits(&vfut, 10, 200, 1000, 70.0, 10.0, 300, 100, 50);
        // max_tot = 1000 - 8*(41-10) = 752; max_nh = 752-200-50.
        assert_eq!(got, 502);
        // Impossible: even rcap does not get below threshold.
        assert_eq!(
            fq_max_win_huff_bits(&vfut, 0, 10, 1000, 70.0, 10.0, 0, 0, 0),
            -1
        );
        // Capped by MAX_BITS_PER_CHANNEL - part2_len.
        let got = fq_max_win_huff_bits(&vfut, 200, 200, 100000, 70.0, 10.0, 0, 0, 50);
        assert_eq!(got, MAX_BITS_PER_CHANNEL - 50);
    }
}
