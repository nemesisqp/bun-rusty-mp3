//! Port of libmp3lame/flame_quant.h (FLAME's RDO quantizer,
//! 14,774 C lines), split into chunk submodules by function group:
//! `nn` (neural weighting), `quant` (band quantization/noise),
//! `build` (unit construction), `search` (scalefactor search),
//! `huff` (exact Huffman costs), `rdoq` (RDOQ passes), `frame`
//! (frame evaluation/DP planning), `solve` (frame solver), `entry`
//! (mask model + flame_cbr_frame entry point). Shared structs live
//! here in the module root.

pub mod build;
pub mod entry;
pub mod frame;
pub mod huff;
pub mod nn;
pub mod quant;
pub mod rdoq;
pub mod search;
pub mod solve;

use std::sync::OnceLock;

use crate::quantize_pvt::adj43;
use crate::tables::{ht, t32l, t33l};
use crate::types::{
    FlameParams, GrInfo, LameInternalFlags, Max, Min, SBMAX_l, FLOAT, SAMPLES_PER_GRANULE, SFBMAX,
};

/// x86-64 SIMD tier for runtime dispatch of hot table scans:
/// 2 = AVX-512F/BW/VL, 1 = AVX2+BMI, 0 = scalar baseline. The
/// clones only widen auto-vectorization; Rust never contracts to
/// FMA or reassociates FP, so every tier produces identical bytes
/// (golden corpus verifies on AVX-512 hardware; scalar/AVX2 tiers
/// run the same source). Cached after first detection.
#[cfg(target_arch = "x86_64")]
pub(crate) fn simd_tier() -> u8 {
    static TIER: OnceLock<u8> = OnceLock::new();
    *TIER.get_or_init(|| {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
        {
            2
        } else if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
            && std::is_x86_feature_detected!("popcnt")
        {
            1
        } else {
            0
        }
    })
}

// ------------------------------------------------------------------
// Constants (flame_quant.h:241-261, 972)
// ------------------------------------------------------------------

/// Port of `FQ_NS` (flame_quant.h:241): quantizer steps kept per
/// band.
pub const FQ_NS: usize = 64;
/// Port of `FQ_SOFF` (flame_quant.h:242): step tables cover steps
/// `-FQ_SOFF .. 299`. Kept `i32` because C uses it in signed step
/// arithmetic (`fq_istep[s + FQ_SOFF]`).
pub const FQ_SOFF: i32 = 130;
/// Port of `FQ_BIG` (flame_quant.h:243).
pub const FQ_BIG: f32 = 1e30;
/// Port of `FQ_NV` (flame_quant.h:244): rounding variants: normal,
/// energy-preserving, two dead zones.
pub const FQ_NV: usize = 4;
/// Port of `FQ_NONE` (flame_quant.h:245).
pub const FQ_NONE: i32 = 0xffff;
/// Port of `FQ_PTS` (flame_quant.h:246): points kept of a frame's
/// rate-distortion curve.
pub const FQ_PTS: usize = 48;
/// Port of `FQ_DENSE` (flame_quant.h:247): points of the curve on
/// each side of its start that are ptstep apart.
pub const FQ_DENSE: usize = 6;
/// Port of `FQ_SPARSE` (flame_quant.h:248): the rest of the curve
/// points are this many times further apart.
pub const FQ_SPARSE: usize = 4;
/// Port of `FQ_DZMAX` (flame_quant.h:249): largest value of a band
/// that is also tried with wider dead zones.
pub const FQ_DZMAX: usize = 2;
/// Port of `FQ_SUB` (flame_quant.h:250): the plan interpolates
/// this many steps between points.
pub const FQ_SUB: usize = 2;
/// Port of `FQ_CLIMB` (flame_quant.h:251): step, in log2(lambda),
/// of the search for the quantization of a frame. A `double`
/// literal in C (no `f` suffix).
pub const FQ_CLIMB: f64 = 0.25;
/// Port of `FQ_DEPTH` (flame_quant.h:252): the tables first serve
/// lambdas down to this far below where the last frame was.
/// `double` in C.
pub const FQ_DEPTH: f64 = 3.0;
/// Port of `FQ_DEEPER` (flame_quant.h:253): and this much further
/// each time that is not enough. `double` in C.
pub const FQ_DEEPER: f64 = 2.0;
/// Port of `FQ_TOPBITS` (flame_quant.h:254): the sampled curve of
/// a frame reaches at least this many times its own bits.
pub const FQ_TOPBITS: f32 = 1.25;
/// Port of `FQ_TAIL` (flame_quant.h:255): table entries kept past
/// the first that is not worth a bit at the floor.
pub const FQ_TAIL: usize = 1;
/// Port of `FQ_SIDEMASK_LOW` (flame_quant.h:256): the mid channel
/// masks the side 5 dB less below about 1.4 kHz, where the ear
/// tells the two apart better.
pub const FQ_SIDEMASK_LOW: f32 = 0.316;
/// Port of `FQ_MOFF` (flame_quant.h:257): largest scalefactor
/// times largest multiplier.
pub const FQ_MOFF: usize = 60;
/// Port of `FQ_GMAX` (flame_quant.h:258): most global gains
/// searched; a multiple of 8.
pub const FQ_GMAX: usize = 40;
/// Port of `FQ_MW` (flame_quant.h:259).
pub const FQ_MW: usize = FQ_GMAX + 56 + 2 * FQ_MOFF + 4;
/// Port of `FQ_MW_L` (flame_quant.h:260): compact L1-resident
/// stride for long blocks (GP<=16: max idx < 88).
pub const FQ_MW_L: usize = 96;
/// Port of `FQ_MUS_NW` (flame_quant.h:272): embedded music
/// specialist weight count (the weights themselves live in `nn`).
pub const FQ_MUS_NW: usize = 1026;
/// Port of `FQ_MUS_SIDE_AIR_W` (flame_quant.h:273).
pub const FQ_MUS_SIDE_AIR_W: f32 = 0.25;
/// Port of `FQ_HMASK` (flame_quant.h:972): one 21-bit code length
/// of a packed Huffman table entry.
pub const FQ_HMASK: u64 = 0x1fffff;

// ------------------------------------------------------------------
// File-scope static tables (flame_quant.h:262-265, 960-1040)
//
// In C these are mutable file-scope arrays filled once by
// fq_tables_init(), guarded by fq_tables_ready. Here they are one
// immutable struct behind a OnceLock: fq_tables() builds them on
// first use (the fq_tables_init() call at flame_quant.h:14495
// becomes a no-op, or a warm-up call to fq_tables()), and call
// sites translate mechanically, e.g. C `fq_istep[s + FQ_SOFF]`
// becomes `fq_tables().fq_istep[(s + FQ_SOFF) as usize]`, or bind
// `let t = fq_tables();` once per function and read `t.fq_istep[..]`.
// Field names keep the C `fq_` prefix so the substitution stays a
// search-and-replace. fq_tables_ready has no analogue; the
// OnceLock is the ready flag.
// ------------------------------------------------------------------

/// The file-scope tables of flame_quant.h: `fq_istep`, `fq_step`,
/// `fq_step34`, `fq_qthr` (lines 262-264) and `fq_hpack`,
/// `fq_mx1_pack`, `fq_c1_pair`, `fq_hclass`, `fq_hcmax`, `fq_hesc`,
/// `fq_esc_t1`, `fq_esc_t2` (lines 960-971), filled by the port of
/// `fq_tables_init()` (lines 984-1040) on first [`fq_tables`] call.
#[derive(Debug, Clone, PartialEq)]
pub struct FqTables {
    pub fq_istep: [f32; (FQ_SOFF + 300) as usize],
    pub fq_step: [f32; (FQ_SOFF + 300) as usize],
    pub fq_step34: [f32; (FQ_SOFF + 300) as usize],
    /// `(m+1) - adj43[m]` for branchless quantization when x < 4.
    pub fq_qthr: [f32; 4],
    /// Code lengths of the Huffman tables that suit a largest
    /// value of 1..15, packed three tables per entry at 21 bits
    /// each, indexed by `x * 16 + y` (flame_quant.h:954-959).
    pub fq_hpack: [[u64; 256]; 6],
    /// For mx==1: 4 lines -> `(ht[1] bits) | (t32l<<21) |
    /// (t33l<<42)`.
    pub fq_mx1_pack: [u64; 16],
    /// For count1 quad p: `t32l[p] | (t33l[p] << 16)`.
    pub fq_c1_pair: [u32; 16],
    pub fq_hclass: [u8; 16],
    /// Largest value of each class.
    pub fq_hcmax: [i32; 6],
    /// The same packing for the two families of tables with
    /// escapes (values clipped to 15).
    pub fq_hesc: [u64; 256],
    /// O(1) escape table lookup by bit-width of (mx - 15).
    pub fq_esc_t1: [u8; 15],
    /// See `fq_esc_t1`.
    pub fq_esc_t2: [u8; 15],
}

/// Port of `fq_tables_init()` (flame_quant.h:984-1040) as the
/// builder behind [`fq_tables`]; the C `fq_tables_ready` early
/// return is the OnceLock's job.
fn fq_tables_build() -> FqTables {
    let mut t = FqTables {
        fq_istep: [0.0; (FQ_SOFF + 300) as usize],
        fq_step: [0.0; (FQ_SOFF + 300) as usize],
        fq_step34: [0.0; (FQ_SOFF + 300) as usize],
        fq_qthr: [0.0; 4],
        fq_hpack: [[0; 256]; 6],
        fq_mx1_pack: [0; 16],
        fq_c1_pair: [0; 16],
        fq_hclass: [0, 0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5],
        fq_hcmax: [1, 2, 3, 5, 7, 15],
        fq_hesc: [0; 256],
        fq_esc_t1: [0; 15],
        fq_esc_t2: [0; 15],
    };
    let mut s = -FQ_SOFF;
    while s < 300 {
        let i = (s + FQ_SOFF) as usize;
        t.fq_istep[i] = 2.0f64.powf(-((s - 210) as f64 * 0.1875)) as f32;
        t.fq_step34[i] = 2.0f64.powf((s - 210) as f64 * 0.1875) as f32;
        t.fq_step[i] = 2.0f64.powf((s - 210) as f64 * 0.25) as f32;
        s += 1;
    }
    {
        let first: [usize; 6] = [1, 2, 5, 7, 10, 13];
        let count: [i32; 6] = [1, 2, 2, 3, 3, 3];
        for c in 0..6 {
            let xlen = ht[first[c]].xlen as i32;
            for x in 0..16i32 {
                for y in 0..16i32 {
                    let mut v: u64 = 0;
                    for tt in 0..3i32 {
                        // a class with fewer tables repeats its last one
                        let hlen = ht[first[c] + Min(tt, count[c] - 1) as usize].hlen;
                        let len: u64 = if x < xlen && y < xlen {
                            hlen[(x * xlen + y) as usize] as u64
                        } else {
                            0
                        };
                        v |= len << (21 * tt);
                    }
                    t.fq_hpack[c][(x * 16 + y) as usize] = v;
                }
            }
        }
        for x in 0..16usize {
            for y in 0..16usize {
                t.fq_hesc[x * 16 + y] =
                    ht[16].hlen[x * 16 + y] as u64 | ((ht[24].hlen[x * 16 + y] as u64) << 21);
            }
        }
        for p in 0..16usize {
            let x0 = (p >> 3) & 1;
            let x1 = (p >> 2) & 1;
            let x2 = (p >> 1) & 1;
            let x3 = p & 1;
            let b1 = ht[1].hlen[x0 * 2 + x1] as u64 + ht[1].hlen[x2 * 2 + x3] as u64;
            t.fq_mx1_pack[p] = b1 | ((t32l[p] as u64) << 21) | ((t33l[p] as u64) << 42);
            t.fq_c1_pair[p] = t32l[p] as u32 | ((t33l[p] as u32) << 16);
        }
        for p in 0..4usize {
            t.fq_qthr[p] = (p + 1) as f32 - adj43[p];
        }
        for p in 0..15i32 {
            let lin = if p == 0 { 0 } else { (1 << p) - 1 };
            let mut t2 = 24;
            while t2 < 32 {
                if ht[t2 as usize].linmax as i32 >= lin {
                    break;
                }
                t2 += 1;
            }
            if t2 > 31 {
                t2 = 31;
            }
            let mut t1 = t2 - 8;
            while t1 < 24 {
                if ht[t1 as usize].linmax as i32 >= lin {
                    break;
                }
                t1 += 1;
            }
            if t1 > 23 {
                t1 = 23;
            }
            t.fq_esc_t1[p as usize] = t1 as u8;
            t.fq_esc_t2[p as usize] = t2 as u8;
        }
    }
    t
}

/// The shared tables, built on first use. Replaces both the C
/// file-scope arrays and the `fq_tables_init()` call
/// (flame_quant.h:14495); see the section comment above.
pub fn fq_tables() -> &'static FqTables {
    static TABLES: OnceLock<FqTables> = OnceLock::new();
    TABLES.get_or_init(fq_tables_build)
}

/// Port of `fq_esc_tables()` (flame_quant.h:974-982): the escape
/// Huffman tables for a largest value `15 + lin`. C writes through
/// two out-pointers; the pair is returned instead.
pub fn fq_esc_tables(lin: i32) -> (u8, u8) {
    let nb = if lin <= 0 {
        0
    } else {
        32 - (lin as u32).leading_zeros() as i32
    };
    let idx = if nb > 14 { 14 } else { nb } as usize;
    let t = fq_tables();
    (t.fq_esc_t1[idx], t.fq_esc_t2[idx])
}

// ------------------------------------------------------------------
// Shared structs. Field names, order and comments are the C ones;
// `Default` is the calloc state. Sizes are large (FqUnit ~135 KB,
// FqFrame ~550 KB, FqState ~950 KB with its scratch): allocate
// state on the heap (`Box::default()` / `vec![..]`), never as a
// stack local the way C locals of fq_hctx are fine.
// ------------------------------------------------------------------

/// Port of `fq_w3_out` (flame_quant.h:931-953): wave-3 residual
/// neural controller output, per band plus globals.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FqW3Out {
    pub dw: [f32; 22],
    pub dm: [f32; 22],
    pub dk: [f32; 22],
    pub dplo: [f32; 22],
    pub dphi: [f32; 22],
    pub dw_side: [f32; 22],
    pub dm_side: [f32; 22],
    pub dk_side: [f32; 22],
    pub dsd: [f32; 22],
    pub denv: [f32; 22],
    pub dfr_resv: f32,
    pub dfr_side: f32,
    pub dmus_mul: f32,
    pub dmb: f32,
    pub dhcap_db: f32,
    pub dair_target: f32,
    pub dair_thr: f32,
    pub hfr_sub: f32,
    pub hf_cont: f32,
    pub lr_air: f32,
    pub lr_hfr: f32,
    pub active: i32,
}

/// Port of `fq_unit` (flame_quant.h:1042-1087): one granule and
/// channel, with its per-band distortion/bits tables per rounding
/// variant and quantizer step.
#[derive(Debug, Clone, PartialEq)]
#[allow(non_snake_case)]
pub struct FqUnit {
    pub active: i32,
    /// Steady high long bands: their hole penalty follows what the
    /// granule before coded.
    pub hyst_mask: u32,
    /// Bands; bands that have a scalefactor.
    pub nb: i32,
    pub nsf: i32,
    pub is_short: i32,
    /// 1 if SHORT_TYPE with mixed_block_flag=1.
    pub is_mixed: i32,
    /// psy_lmax (0 for pure short, 8 for MPEG-1 mixed).
    pub nl: i32,
    /// First short sfb (0 for pure short, 3 for mixed).
    pub sfb_smin: i32,
    /// slen1/slen2 split (18 pure short, 17 MPEG-1 mixed).
    pub sfbdivide: i32,
    pub start: [i32; SFBMAX + 1],
    /// Effective line count for hole penalty.
    pub n_eff: [i32; SFBMAX],
    /// Hole penalty kappa for this unit.
    pub kappa_u: f32,
    /// Sub-masking (x<=1) distortion exponent for this unit.
    pub p_lo_u: f32,
    /// Unmasked (x>1) distortion exponent for this unit (0 = same
    /// as p).
    pub p_hi_u: f32,
    /// 3.0103 / hole_db.
    pub hole_scale: f32,
    /// 10^(-hole_db / 10): eq <= en * hole_floor saturates
    /// penalty.
    pub hole_floor: f32,
    pub w: [f32; SFBMAX],
    pub xmin: [f32; SFBMAX],
    pub en: [f32; SFBMAX],
    pub xa: [f32; SFBMAX],
    pub inv_xmin: [f32; SFBMAX],
    pub inv_en: [f32; SFBMAX],
    pub wxa: [f32; SFBMAX],
    pub kn: [f32; SFBMAX],
    /// Distortion and hole penalty of the band when it is all
    /// zero.
    pub dz: [f32; SFBMAX],
    pub pz: [f32; SFBMAX],
    /// Smallest step that quantizes the band to zero.
    pub szero: [i32; SFBMAX],
    /// Table entries; entry k is step szero - k.
    pub kmax: [i32; SFBMAX],
    /// The table stops where finer steps were not worth it at the
    /// floor.
    pub trunc: [u8; SFBMAX],
    /// Bitmask of populated extra variants (bit 1=v1, 2=v2, 3=v3).
    pub has_v: [u8; SFBMAX],
    /// [lo, hi) populated k range per variant.
    pub vk_lo: [[u8; SFBMAX]; FQ_NV],
    pub vk_hi: [[u8; SFBMAX]; FQ_NV],
    pub mxp: [f32; SFBMAX],
    pub dist: [[[f32; FQ_NS]; SFBMAX]; FQ_NV],
    /// Bits as float; an unavailable variant has dist FQ_BIG and
    /// fb = fbp = 0.
    pub fb: [[[f32; FQ_NS]; SFBMAX]; FQ_NV],
    /// fb + pen (so pen = fbp - fb; saves 240 KB/frame).
    pub fbp: [[[f32; FQ_NS]; SFBMAX]; FQ_NV],
    /// At the current lambda.
    pub C: [[f32; FQ_NS]; SFBMAX],
    pub var: [[u8; FQ_NS]; SFBMAX],
    /// Scale of the hole penalty (1, or less if the frame can't
    /// afford it).
    pub ks: f32,
    /// Largest unconstrained best step of a nonzero band.
    pub sbest: i32,
    /// Effective hole_lam_cap.
    pub hcap_u: f32,
    /// Stereo passage envelope in [0, 1].
    pub stereo_t_u: f32,
    /// 1 if M/S side channel.
    pub is_side_u: i32,
    /// Per-band diffuse HF envelope distortion blend.
    pub env_beta: [f32; SFBMAX],
    /// Precomputed sqrt(en[b]).
    pub sqrt_en: [f32; SFBMAX],
    /// Per-band sub-masking distortion exponent.
    pub p_lo_b: [f32; SFBMAX],
    /// Per-band unmasked distortion exponent.
    pub p_hi_b: [f32; SFBMAX],
    /// Bark frequency per band.
    pub zb_u: [f32; SFBMAX],
    /// Target energy fraction for count1 HF air coding.
    pub air_target_u: f32,
    /// Min line magnitude threshold for count1 HF air coding.
    pub air_thr_u: f32,
    /// Highest non-zero band (for exact rzero trim).
    pub last_active_b: i32,
    pub frame_seed_u: u32,
    /// 1 if universal or music HF air coding enabled.
    pub u_air_on: i32,
}

/// Port of `fq_choice` (flame_quant.h:1089-1099): one unit's
/// chosen quantization.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(non_snake_case)]
pub struct FqChoice {
    pub g: i32,
    pub scale: i32,
    pub pre: i32,
    pub comp: i32,
    /// scfsi classes that reuse the scalefactors of the first
    /// granule.
    pub share: i32,
    pub sbg: [i32; 3],
    pub sf: [i32; SFBMAX],
    /// Table entry per band, 0 = zeroed.
    pub k: [i32; SFBMAX],
    /// Rounding variant per band.
    pub v: [i32; SFBMAX],
    pub D: f32,
    pub estbits: i32,
}

/// Port of `fq_frame` (flame_quant.h:1101-1136): one frame in the
/// lookahead queue, with its units, rate-distortion curve and
/// reservoir-DP tables.
#[derive(Debug, Clone, PartialEq)]
pub struct FqFrame {
    pub tt: [[GrInfo; 2]; 2],
    pub xrpow: [[[FLOAT; SAMPLES_PER_GRANULE]; 2]; 2],
    pub units: [FqUnit; 4],
    pub mode_ext: i32,
    pub padding: i32,
    /// Per channel: the scfsi classes shared by the last
    /// evaluation.
    pub share: [i32; 2],
    /// Main data bits of the frame's own slot.
    pub mean_bits: i32,
    pub frame_seed_f: u32,
    /// The tables hold what lambdas from here up can want.
    pub l2_floor: f64,
    pub npts: i32,
    /// No point of the curve is real.
    pub unsampled: i32,
    /// Ascending log2(lambda), so bits descend.
    pub pt_l2: [f32; FQ_PTS],
    pub pt_bits: [i32; FQ_PTS],
    pub pt_D: [f32; FQ_PTS],
    /// The curve as the plan sees it: the points and steps between
    /// them.
    pub nsub: i32,
    pub sub_bits: [i32; FQ_PTS * FQ_SUB],
    pub sub_D: [f32; FQ_PTS * FQ_SUB],
    /// Precomputed deduplicated reservoir-DP shift/D tables for
    /// 16/8/4/2-byte grids.
    pub dp_R: i32,
    pub np16: i32,
    pub np8: i32,
    pub np4: i32,
    pub np2: i32,
    pub p16_shift: [i16; FQ_PTS],
    pub p8_shift: [i16; FQ_PTS],
    pub p4_shift: [i16; FQ_PTS],
    pub p2_shift: [i16; FQ_PTS * FQ_SUB],
    pub p16_D: [f32; FQ_PTS],
    pub p8_D: [f32; FQ_PTS],
    pub p4_D: [f32; FQ_PTS],
    pub p2_D: [f32; FQ_PTS * FQ_SUB],
    /// Pre-analysis staging state for exact 1-frame bidirectional
    /// neural lookahead.
    pub built: i32,
    /// hyst_mask has been applied to the tables.
    pub hyst_done: i32,
    pub resv_max_f: i32,
    pub stereo_t_env_f: f32,
    pub r_sm_f: [f32; 2],
    pub saved_xmin: [[[FLOAT; SFBMAX]; 2]; 2],
    pub cur_en_f: [[[f32; 22]; 2]; 2],
    /// Virtual (L-R)/sqrt2 band energy for LR-frame NN.
    pub virt_side_f: [[f32; 22]; 2],
    pub virt_side_ok: [i32; 2],
    pub tonal_f: [[[f32; 22]; 2]; 2],
    pub ath_f: [[[f32; 22]; 2]; 2],
    pub nb_f: [[i32; 2]; 2],
}

/// Port of `fq_hlayout` (flame_quant.h:1138-1141): Huffman region
/// layout of one granule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FqHlayout {
    pub bigv: i32,
    pub c1_end: i32,
    pub r0_end: i32,
    pub r1_end: i32,
    pub r0c: i32,
    pub r1c: i32,
    pub c1bits: i32,
    pub tbl: [i32; 3],
    pub c1tbl: i32,
}

/// Port of `fq_hcache` (flame_quant.h:1143-1147): cached per-band
/// Huffman pair sums by class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FqHcache {
    pub bm: [i32; SBMAX_l],
    pub bacc: [[u64; SBMAX_l]; 7],
    pub have_cls: i32,
}

/// Port of `fq_band_cache` (flame_quant.h:1149-1155): cached
/// per-band noise/distortion of the last evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FqBandCache {
    pub noise: [f32; SBMAX_l],
    pub eq: [f32; SBMAX_l],
    pub dist: [f32; SBMAX_l],
    pub pen: [f32; SBMAX_l],
    pub valid_mask: u32,
}

/// Port of `fq_scratch` (flame_quant.h:1157-1177): search scratch
/// space. `M_long`/`M_short` are band-major so all 9 rows of a
/// band sit contiguously in L1 cache (row 0 = level 0; rows 1..4 =
/// mi=0, c=1..4; rows 5..8 = mi=1, c=1..4). M_long fits entirely
/// inside L1D cache (22 * 9 * 96 * 4 = 76 KB).
#[derive(Debug, Clone, PartialEq)]
#[allow(non_snake_case)]
pub struct FqScratch {
    pub M_long: [[[f32; FQ_MW_L]; 9]; 22],
    pub M_short: [[[f32; FQ_MW]; 9]; SFBMAX],
    pub use_long_m: i32,
    /// Statistics: estimated and real bits of all evaluations.
    pub est: f64,
    pub real: f64,
    /// The choice that each unit of the frame under evaluation
    /// holds in its granule, and its size: the same choice again
    /// need not be written again.
    pub last: [FqChoice; 4],
    pub last_bits: [i32; 4],
    pub last_valid: [i32; 4],
    pub last_rdoq: [i32; 4],
    pub last_D: [f32; 4],
    pub last_l2: [f64; 4],
    pub last_hc: [FqHcache; 4],
    pub last_lo: [FqHlayout; 4],
    pub last_bc: [FqBandCache; 4],
    pub last_hc_valid: [i32; 4],
    /// The last evaluation changed no unit.
    pub same: i32,
}

/// Port of `fq_geom` (flame_quant.h:2269-2290): per-block-type
/// band geometry and masking tables.
#[derive(Debug, Clone, PartialEq)]
#[allow(non_snake_case)]
pub struct FqGeom {
    pub ready: i32,
    pub nb: i32,
    pub nsf: i32,
    /// Center frequency in Bark.
    pub zb: [f32; SFBMAX],
    /// Width in Bark.
    pub wz: [f32; SFBMAX],
    /// Lowpass-clipped tilted band weight for fq_build.
    pub w_band: [f32; SFBMAX],
    /// Per-band hole-penalty multiplier (default 1.0).
    pub kap_mul: [f32; SFBMAX],
    /// Per-granule dynamic p_lo / p_hi offsets from fq_nn_eval.
    pub dp_lo: f32,
    pub dp_hi: f32,
    /// Effective line count for hole penalty.
    pub n_eff: [i32; SFBMAX],
    /// Factor on the threshold from the hf_offset option.
    pub hf: [f32; SFBMAX],
    /// 0..1 Bark ramp 21.4..24.2 (~8.3..15.5 kHz) for
    /// hf_rolloff/stereo_hf.
    pub sthf: [f32; SFBMAX],
    /// How much of the energy of band k masks in band b.
    pub S: [[f32; SFBMAX]; SFBMAX],
    pub mus_dplo: [f32; SFBMAX],
    pub mus_dphi: [f32; SFBMAX],
    pub mus_dsphi: [f32; SFBMAX],
    pub mus_env: [f32; SFBMAX],
    pub mus_hcap_mul: f32,
    pub mus_active: i32,
    pub air_target_g: f32,
    pub air_thr_g: f32,
    pub u_active: i32,
}

/// Port of `fq_state` (flame_quant.h:2292-2323): the whole FLAME
/// lookahead state, C `void *flame` in `lame_internal_flags`.
/// Pointer fields become owners: `q` (C ring buffer of `cap`
/// frames, indexed `(head + i) % cap`) is a `Vec`, `rdo_trial` an
/// `Option<Box<..>>`, and `Vfut` — in C always `&V[0][0]` or
/// `&V[1][0]`, the ping-pong plan values, never NULL-checked — is
/// the row index into `V`, so C `Vfut[r]` reads
/// `st.V[st.Vfut][r]` and passing it on is `&st.V[st.Vfut]`.
#[derive(Debug, Clone, PartialEq)]
#[allow(non_snake_case)]
pub struct FqState {
    pub p: FlameParams,
    /// Long, short.
    pub geom: [FqGeom; 2],
    /// The side_mask option as a factor.
    pub side_mask: f32,
    pub sc: FqScratch,
    /// C `fq_frame *q`: the lookahead ring buffer. Frames are
    /// boxed (~550 KB each): the C ring holds pointers, and moving
    /// a frame by value would memcpy it several times per frame.
    pub q: Vec<Box<FqFrame>>,
    /// Spare frame swapped into a ring slot while its frame is
    /// taken out for analysis/solve (see entry::take_frame).
    pub spare: Option<Box<FqFrame>>,
    /// C `fq_frame *rdo_trial`.
    pub rdo_trial: Option<Box<FqFrame>>,
    pub cap: i32,
    pub head: i32,
    pub count: i32,
    /// Frames written. C `long`.
    pub nout: i64,
    /// Where the last analysed frame used about its own bits.
    pub l2_center: f64,
    /// Smooth ~1s IIR envelope of ms_ener_ratio (-1 =
    /// uninitialized).
    pub stereo_env: f32,
    /// Previous granule band energies for temporal features /
    /// hysteresis.
    pub prev_en: [[f32; SFBMAX]; 2],
    pub prev_en_ok: [i32; 2],
    pub ema_le: f32,
    pub ema_le_ok: i32,
    pub ema_le_fast: f32,
    pub ema_le_fast_ok: i32,
    /// Whether band was coded nonzero in previous written granule.
    pub prev_coded: [[u8; 22]; 2],
    pub prev_coded_ok: i32,
    /// Running EMA of (rdoq bits / raw bits) for curve
    /// calibration.
    pub rdoq_b_ratio: f32,
    /// Running EMA of (rdoq bits / est bits) for search-only
    /// Stage 1.
    pub est_b_ratio: f32,
    /// Running EMA of (rdoq D / raw D) for fast coarse search.
    pub rdoq_D_ratio: f32,
    /// Running EMAs for pure-proxy lookahead curve calibration.
    pub proxy_b_ratio: f32,
    pub proxy_D_ratio: f32,
    /// Lambda of the last frame written.
    pub l2_last: f64,
    pub V: [[f32; 512]; 2],
    /// From the last plan: the value of the reservoir, in bytes,
    /// after the first frame. Row index into `V`; see the struct
    /// comment.
    pub Vfut: usize,
    /// The reservoir before that frame, and the most it may leave.
    pub r0: i32,
    pub rcap0: i32,
    /// The values after a frame, padded below (cannot be afforded)
    /// and above (reservoir full).
    pub Vp: [f32; 3 * 512 + 16],
    pub sumD: f64,
    pub sumBits: f64,
    pub sumBudget: f64,
    pub sumPart2: f64,
    pub sumScfsi: f64,
    pub sumShort: f64,
    pub sumLR: f64,
}

/// Port of `fq_air_quads` (flame_quant.h:3691-3700): count1
/// quad candidates for diffuse HF air coding.
#[derive(Debug, Clone, PartialEq)]
pub struct FqAirQuads {
    pub nq: i32,
    pub has_dith: i32,
    pub ord: [u8; SAMPLES_PER_GRANULE / 4 + 4],
    pub len: [u8; SAMPLES_PER_GRANULE / 4 + 4],
    pub idx: [[u16; 4]; SAMPLES_PER_GRANULE / 4 + 4],
    pub xp: [[f32; 4]; SAMPLES_PER_GRANULE / 4 + 4],
    pub dith: [[f32; 4]; SAMPLES_PER_GRANULE / 4 + 4],
    pub xpd: [[f32; 4]; SAMPLES_PER_GRANULE / 4 + 4],
}

/// Port of `fq_hctx` (flame_quant.h:7205-7215): exact-Huffman
/// cost context over one granule's quantized values. C holds raw
/// pointers to the caller's `ix` and scalefactor-band tables; here
/// they are borrowed slices, so the context carries their
/// lifetime. `Default` is the zeroed C struct with empty slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FqHctx<'a> {
    pub ix: &'a [i32],
    pub sfb: &'a [i32],
    /// Bands that lie wholly inside the big values.
    pub nfull: i32,
    /// Classes whose sums are there.
    pub have: i32,
    /// Classes whose partial tail [sfb[nfull]..tail_end) is
    /// cached.
    pub tail_have: i32,
    pub tail_end: i32,
    /// Largest value of each band.
    pub m: [i32; SBMAX_l],
    pub ps: [[u64; SBMAX_l + 1]; 7],
    pub tail_acc: [u64; 7],
}

/// Port of `flame_free()` (flame_quant.h:2325-2342): print the
/// verbose statistics, then release the FLAME state. The C
/// `free()`s are the drop of the owned state.
pub fn flame_free(gfc: &mut LameInternalFlags) {
    if let Some(st) = gfc.flame.take() {
        if st.p.verbose != 0 {
            eprint!(
                "flame: frames={} D/frame={:.4} bits/budget={:.4} part2={:.4} scfsi={:.3} short={:.3} lr={:.3}\n",
                st.nout,
                st.sumD / Max(1, st.nout) as f64,
                st.sumBits / Max(1.0, st.sumBudget),
                st.sumPart2 / Max(1.0, st.sumBits),
                st.sumScfsi / Max(1, st.nout) as f64 / 8.0,
                st.sumShort / Max(1, st.nout) as f64 / 4.0,
                st.sumLR / Max(1, st.nout) as f64,
            );
        }
        if st.p.verbose != 0 {
            eprint!(
                "flame: real/estimated bits={:.4}\n",
                st.sc.real / Max(1.0, st.sc.est)
            );
        }
        // st (with q and rdo_trial) drops here: C free()s.
    }
}

/// Port of `flame_pending()` (flame_quant.h:2344-2350): frames
/// analysed but not written yet.
pub fn flame_pending(gfc: &LameInternalFlags) -> i32 {
    match &gfc.flame {
        Some(st) => st.count,
        None => 0,
    }
}

// Manual `Default` (= calloc) for the structs whose arrays exceed
// the std `[T; N]: Default` limit of N <= 32, as in types.rs.

impl Default for FqUnit {
    fn default() -> Self {
        Self {
            active: 0,
            hyst_mask: 0,
            nb: 0,
            nsf: 0,
            is_short: 0,
            is_mixed: 0,
            nl: 0,
            sfb_smin: 0,
            sfbdivide: 0,
            start: [0; SFBMAX + 1],
            n_eff: [0; SFBMAX],
            kappa_u: 0.0,
            p_lo_u: 0.0,
            p_hi_u: 0.0,
            hole_scale: 0.0,
            hole_floor: 0.0,
            w: [0.0; SFBMAX],
            xmin: [0.0; SFBMAX],
            en: [0.0; SFBMAX],
            xa: [0.0; SFBMAX],
            inv_xmin: [0.0; SFBMAX],
            inv_en: [0.0; SFBMAX],
            wxa: [0.0; SFBMAX],
            kn: [0.0; SFBMAX],
            dz: [0.0; SFBMAX],
            pz: [0.0; SFBMAX],
            szero: [0; SFBMAX],
            kmax: [0; SFBMAX],
            trunc: [0; SFBMAX],
            has_v: [0; SFBMAX],
            vk_lo: std::array::from_fn(|_| [0; SFBMAX]),
            vk_hi: std::array::from_fn(|_| [0; SFBMAX]),
            mxp: [0.0; SFBMAX],
            dist: std::array::from_fn(|_| std::array::from_fn(|_| [0.0; FQ_NS])),
            fb: std::array::from_fn(|_| std::array::from_fn(|_| [0.0; FQ_NS])),
            fbp: std::array::from_fn(|_| std::array::from_fn(|_| [0.0; FQ_NS])),
            C: std::array::from_fn(|_| [0.0; FQ_NS]),
            var: std::array::from_fn(|_| [0; FQ_NS]),
            ks: 0.0,
            sbest: 0,
            hcap_u: 0.0,
            stereo_t_u: 0.0,
            is_side_u: 0,
            env_beta: [0.0; SFBMAX],
            sqrt_en: [0.0; SFBMAX],
            p_lo_b: [0.0; SFBMAX],
            p_hi_b: [0.0; SFBMAX],
            zb_u: [0.0; SFBMAX],
            air_target_u: 0.0,
            air_thr_u: 0.0,
            last_active_b: 0,
            frame_seed_u: 0,
            u_air_on: 0,
        }
    }
}

impl Default for FqChoice {
    fn default() -> Self {
        Self {
            g: 0,
            scale: 0,
            pre: 0,
            comp: 0,
            share: 0,
            sbg: [0; 3],
            sf: [0; SFBMAX],
            k: [0; SFBMAX],
            v: [0; SFBMAX],
            D: 0.0,
            estbits: 0,
        }
    }
}

impl Default for FqFrame {
    fn default() -> Self {
        Self {
            tt: std::array::from_fn(|_| std::array::from_fn(|_| GrInfo::default())),
            xrpow: std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| 0.0))),
            units: std::array::from_fn(|_| FqUnit::default()),
            mode_ext: 0,
            padding: 0,
            share: [0; 2],
            mean_bits: 0,
            frame_seed_f: 0,
            l2_floor: 0.0,
            npts: 0,
            unsampled: 0,
            pt_l2: [0.0; FQ_PTS],
            pt_bits: [0; FQ_PTS],
            pt_D: [0.0; FQ_PTS],
            nsub: 0,
            sub_bits: [0; FQ_PTS * FQ_SUB],
            sub_D: [0.0; FQ_PTS * FQ_SUB],
            dp_R: 0,
            np16: 0,
            np8: 0,
            np4: 0,
            np2: 0,
            p16_shift: [0; FQ_PTS],
            p8_shift: [0; FQ_PTS],
            p4_shift: [0; FQ_PTS],
            p2_shift: [0; FQ_PTS * FQ_SUB],
            p16_D: [0.0; FQ_PTS],
            p8_D: [0.0; FQ_PTS],
            p4_D: [0.0; FQ_PTS],
            p2_D: [0.0; FQ_PTS * FQ_SUB],
            built: 0,
            hyst_done: 0,
            resv_max_f: 0,
            stereo_t_env_f: 0.0,
            r_sm_f: [0.0; 2],
            saved_xmin: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| 0.0))
            }),
            cur_en_f: std::array::from_fn(|_| std::array::from_fn(|_| [0.0; 22])),
            virt_side_f: std::array::from_fn(|_| [0.0; 22]),
            virt_side_ok: [0; 2],
            tonal_f: std::array::from_fn(|_| std::array::from_fn(|_| [0.0; 22])),
            ath_f: std::array::from_fn(|_| std::array::from_fn(|_| [0.0; 22])),
            nb_f: std::array::from_fn(|_| [0; 2]),
        }
    }
}

impl Default for FqScratch {
    fn default() -> Self {
        Self {
            M_long: std::array::from_fn(|_| std::array::from_fn(|_| [0.0; FQ_MW_L])),
            M_short: std::array::from_fn(|_| std::array::from_fn(|_| [0.0; FQ_MW])),
            use_long_m: 0,
            est: 0.0,
            real: 0.0,
            last: std::array::from_fn(|_| FqChoice::default()),
            last_bits: [0; 4],
            last_valid: [0; 4],
            last_rdoq: [0; 4],
            last_D: [0.0; 4],
            last_l2: [0.0; 4],
            last_hc: std::array::from_fn(|_| FqHcache::default()),
            last_lo: std::array::from_fn(|_| FqHlayout::default()),
            last_bc: std::array::from_fn(|_| FqBandCache::default()),
            last_hc_valid: [0; 4],
            same: 0,
        }
    }
}

impl Default for FqGeom {
    fn default() -> Self {
        Self {
            ready: 0,
            nb: 0,
            nsf: 0,
            zb: [0.0; SFBMAX],
            wz: [0.0; SFBMAX],
            w_band: [0.0; SFBMAX],
            kap_mul: [0.0; SFBMAX],
            dp_lo: 0.0,
            dp_hi: 0.0,
            n_eff: [0; SFBMAX],
            hf: [0.0; SFBMAX],
            sthf: [0.0; SFBMAX],
            S: std::array::from_fn(|_| [0.0; SFBMAX]),
            mus_dplo: [0.0; SFBMAX],
            mus_dphi: [0.0; SFBMAX],
            mus_dsphi: [0.0; SFBMAX],
            mus_env: [0.0; SFBMAX],
            mus_hcap_mul: 0.0,
            mus_active: 0,
            air_target_g: 0.0,
            air_thr_g: 0.0,
            u_active: 0,
        }
    }
}

impl Default for FqState {
    fn default() -> Self {
        Self {
            p: FlameParams::default(),
            geom: std::array::from_fn(|_| FqGeom::default()),
            side_mask: 0.0,
            sc: FqScratch::default(),
            q: Vec::new(),
            spare: None,
            rdo_trial: None,
            cap: 0,
            head: 0,
            count: 0,
            nout: 0,
            l2_center: 0.0,
            stereo_env: 0.0,
            prev_en: std::array::from_fn(|_| [0.0; SFBMAX]),
            prev_en_ok: [0; 2],
            ema_le: 0.0,
            ema_le_ok: 0,
            ema_le_fast: 0.0,
            ema_le_fast_ok: 0,
            prev_coded: std::array::from_fn(|_| [0; 22]),
            prev_coded_ok: 0,
            rdoq_b_ratio: 0.0,
            est_b_ratio: 0.0,
            rdoq_D_ratio: 0.0,
            proxy_b_ratio: 0.0,
            proxy_D_ratio: 0.0,
            l2_last: 0.0,
            V: std::array::from_fn(|_| [0.0; 512]),
            Vfut: 0,
            r0: 0,
            rcap0: 0,
            Vp: [0.0; 3 * 512 + 16],
            sumD: 0.0,
            sumBits: 0.0,
            sumBudget: 0.0,
            sumPart2: 0.0,
            sumScfsi: 0.0,
            sumShort: 0.0,
            sumLR: 0.0,
        }
    }
}

impl Default for FqAirQuads {
    fn default() -> Self {
        Self {
            nq: 0,
            has_dith: 0,
            ord: [0; SAMPLES_PER_GRANULE / 4 + 4],
            len: [0; SAMPLES_PER_GRANULE / 4 + 4],
            idx: std::array::from_fn(|_| [0; 4]),
            xp: std::array::from_fn(|_| [0.0; 4]),
            dith: std::array::from_fn(|_| [0.0; 4]),
            xpd: std::array::from_fn(|_| [0.0; 4]),
        }
    }
}
