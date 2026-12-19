//! Shared vocabulary ported from the FLAME/LAME C headers:
//! machine.h, encoder.h, l3side.h, quantize_pvt.h, psymodel.h,
//! gain_analysis.h, bitstream.h, reservoir.h, tables.h, fft.h,
//! fft_pvt.h, newmdct.h, quantize.h, VbrTag.h, version.h,
//! lame_global_flags.h and util.h.
//!
//! Conventions (PORTING.md): struct/enum names are CamelCase of the
//! C name with `_t`/`_e`/`_s` suffixes dropped; field names, enum
//! variants and constant names are identical to C so later modules
//! translate mechanically. Function declarations belong to their
//! own module files and are not repeated here; the exceptions are
//! the tiny pure inline helpers (`float_is_finite`, `eq`, ...).
//! `Default` is the C calloc state (all zero / NULL / false).

use crate::api::*;

// ------------------------------------------------------------------
// machine.h
// ------------------------------------------------------------------

/// Port of `FLOAT` (machine.h): at least 32 bits; the reference
/// build uses `float`.
#[allow(non_camel_case_types)]
pub type FLOAT = f32;

/// Port of `sample_t` (machine.h).
#[allow(non_camel_case_types)]
pub type sample_t = FLOAT;

/// Port of `FLOAT_MAX` (machine.h).
pub const FLOAT_MAX: FLOAT = f32::MAX;

/// Port of the `multiple_of(CHUNK, COUNT)` macro (machine.h), as a
/// const fn so it also works in array lengths like the C uses.
pub const fn multiple_of(chunk: usize, count: usize) -> usize {
    if count < 1 || chunk < 1 || count % chunk == 0 {
        count
    } else {
        count + chunk - count % chunk
    }
}

/// Port of the `EQ(a, b)` macro (machine.h). C evaluates `fabs` in
/// double even for `float` operands, so this takes `f64`; callers
/// pass `a as f64` where the C code passed a `FLOAT`.
pub fn eq(a: f64, b: f64) -> bool {
    if a.abs() > b.abs() {
        (a - b).abs() <= a.abs() * 1e-6f32 as f64
    } else {
        (a - b).abs() <= b.abs() * 1e-6f32 as f64
    }
}

/// Port of the `NEQ(a, b)` macro (machine.h).
pub fn neq(a: f64, b: f64) -> bool {
    !eq(a, b)
}

/// Port of `float_is_finite()` (machine.h). The C original reads the
/// raw bits through a volatile to survive `-ffast-math`; Rust has
/// no fast-math, so `is_finite` is exact.
pub fn float_is_finite(x: f32) -> bool {
    x.is_finite()
}

/// Port of `double_is_finite()` (machine.h).
pub fn double_is_finite(x: f64) -> bool {
    x.is_finite()
}

// ------------------------------------------------------------------
// encoder.h
// ------------------------------------------------------------------

/// Port of `ENCDELAY` (encoder.h): encoder delay in samples.
pub const ENCDELAY: i32 = 576;
/// Port of `POSTDELAY` (encoder.h).
pub const POSTDELAY: i32 = 1152;
/// Port of `MDCTDELAY` (encoder.h).
pub const MDCTDELAY: i32 = 48;
/// Port of `FFTOFFSET` (encoder.h).
pub const FFTOFFSET: i32 = 224 + MDCTDELAY;
/// Port of `DECDELAY` (encoder.h).
pub const DECDELAY: i32 = 528;
/// Port of `SBLIMIT` (encoder.h): number of subbands.
pub const SBLIMIT: usize = 32;
/// Port of `SAMPLES_PER_GRANULE` (encoder.h).
pub const SAMPLES_PER_GRANULE: usize = 576;
/// Port of `SUBBAND_SAMPLES` (encoder.h).
pub const SUBBAND_SAMPLES: usize = 18;
/// Port of `SUBBAND_LOOKBACK` (encoder.h).
pub const SUBBAND_LOOKBACK: usize = 286;
/// Port of `CBANDS` (encoder.h): partition bands.
pub const CBANDS: usize = 64;
/// Port of `SBPSY_l` (encoder.h).
#[allow(non_upper_case_globals)]
pub const SBPSY_l: usize = 21;
/// Port of `SBPSY_s` (encoder.h).
#[allow(non_upper_case_globals)]
pub const SBPSY_s: usize = 12;
/// Port of `SBPSY_l_8KHZ` (encoder.h).
#[allow(non_upper_case_globals)]
pub const SBPSY_l_8KHZ: usize = 17;
/// Port of `SBPSY_s_8KHZ` (encoder.h).
#[allow(non_upper_case_globals)]
pub const SBPSY_s_8KHZ: usize = 9;
/// Port of `SBMAX_l` (encoder.h): total long scalefactor bands.
#[allow(non_upper_case_globals)]
pub const SBMAX_l: usize = 22;
/// Port of `SBMAX_s` (encoder.h): total short scalefactor bands.
#[allow(non_upper_case_globals)]
pub const SBMAX_s: usize = 13;
/// Port of `PSFB21` (encoder.h).
pub const PSFB21: usize = 6;
/// Port of `PSFB12` (encoder.h).
pub const PSFB12: usize = 6;
/// Port of `BLKSIZE` (encoder.h): long FFT size.
pub const BLKSIZE: usize = 1024;
/// Port of `HBLKSIZE` (encoder.h).
pub const HBLKSIZE: usize = BLKSIZE / 2 + 1;
/// Port of `BLKSIZE_s` (encoder.h): short FFT size.
#[allow(non_upper_case_globals)]
pub const BLKSIZE_s: usize = 256;
/// Port of `HBLKSIZE_s` (encoder.h).
#[allow(non_upper_case_globals)]
pub const HBLKSIZE_s: usize = BLKSIZE_s / 2 + 1;
/// Port of `NORM_TYPE` (encoder.h): block type.
pub const NORM_TYPE: i32 = 0;
/// Port of `START_TYPE` (encoder.h): block type.
pub const START_TYPE: i32 = 1;
/// Port of `SHORT_TYPE` (encoder.h): block type.
pub const SHORT_TYPE: i32 = 2;
/// Port of `STOP_TYPE` (encoder.h): block type.
pub const STOP_TYPE: i32 = 3;

/// Port of `enum MPEGChannelMode` (encoder.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum MpegChannelMode {
    #[default]
    MPG_MD_LR_LR = 0,
    MPG_MD_LR_I = 1,
    MPG_MD_MS_LR = 2,
    MPG_MD_MS_I = 3,
}

// ------------------------------------------------------------------
// l3side.h
// ------------------------------------------------------------------

/// Port of `SFBMAX` (l3side.h): max scalefactor band.
pub const SFBMAX: usize = SBMAX_s * 3;

/// Port of `scalefac_struct` (l3side.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalefacStruct {
    pub l: [i32; 1 + SBMAX_l],
    pub s: [i32; 1 + SBMAX_s],
    pub psfb21: [i32; 1 + PSFB21],
    pub psfb12: [i32; 1 + PSFB12],
}

impl Default for ScalefacStruct {
    fn default() -> Self {
        Self {
            l: [0; 1 + SBMAX_l],
            s: [0; 1 + SBMAX_s],
            psfb21: [0; 1 + PSFB21],
            psfb12: [0; 1 + PSFB12],
        }
    }
}

/// Port of `III_psy_xmin` (l3side.h).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IiiPsyXmin {
    pub l: [FLOAT; SBMAX_l],
    pub s: [[FLOAT; 3]; SBMAX_s],
}

impl Default for IiiPsyXmin {
    fn default() -> Self {
        Self {
            l: [0.0; SBMAX_l],
            s: [[0.0; 3]; SBMAX_s],
        }
    }
}

/// Port of `III_psy_ratio` (l3side.h).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct IiiPsyRatio {
    pub thm: IiiPsyXmin,
    pub en: IiiPsyXmin,
}

/// Port of `gr_granule` (l3side.h): what is fixed for one granule
/// and channel before its quantization starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrGranule {
    pub xr: [FLOAT; SAMPLES_PER_GRANULE],
    pub width: [i32; SFBMAX],
    pub window: [i32; SFBMAX],
    pub block_type: i32,
    pub mixed_block_flag: i32,
    pub sfb_lmax: i32,
    pub sfb_smin: i32,
    pub psy_lmax: i32,
    pub sfbmax: i32,
    pub psymax: i32,
    pub sfbdivide: i32,
    pub max_nonzero_coeff: i32,
    /// C `char[SFBMAX]`, used as boolean flags.
    pub energy_above_cutoff: [u8; SFBMAX],
}

impl Default for GrGranule {
    fn default() -> Self {
        Self {
            xr: [0.0; SAMPLES_PER_GRANULE],
            width: [0; SFBMAX],
            window: [0; SFBMAX],
            block_type: 0,
            mixed_block_flag: 0,
            sfb_lmax: 0,
            sfb_smin: 0,
            psy_lmax: 0,
            sfbmax: 0,
            psymax: 0,
            sfbdivide: 0,
            max_nonzero_coeff: 0,
            energy_above_cutoff: [0; SFBMAX],
        }
    }
}

/// Port of `gr_huffman` (l3side.h): Huffman regions, tables, bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GrHuffman {
    pub part2_3_length: i32,
    pub big_values: i32,
    pub count1: i32,
    pub count1bits: i32,
    pub count1table_select: i32,
    pub region0_count: i32,
    pub region1_count: i32,
    pub table_select: [i32; 3],
}

/// Port of `gr_quant` (l3side.h): quantized values, scalefactors,
/// gains of one granule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrQuant {
    /// C `const int *sfb_partition_table`, pointing into one of the
    /// static `sfBandIndex` rows (takehiro module); a static slice
    /// replaces the raw pointer. `None` is C NULL.
    pub sfb_partition_table: Option<&'static [i32]>,
    pub xrpow_max: FLOAT,
    pub global_gain: i32,
    pub scalefac_scale: i32,
    pub preflag: i32,
    pub scalefac_compress: i32,
    pub part2_length: i32,
    pub subblock_gain: [i32; 3 + 1],
    pub slen: [i32; 4],
    pub scalefac: [i32; SFBMAX],
    pub l3_enc: [i32; SAMPLES_PER_GRANULE],
}

impl Default for GrQuant {
    fn default() -> Self {
        Self {
            sfb_partition_table: None,
            xrpow_max: 0.0,
            global_gain: 0,
            scalefac_scale: 0,
            preflag: 0,
            scalefac_compress: 0,
            part2_length: 0,
            subblock_gain: [0; 4],
            slen: [0; 4],
            scalefac: [0; SFBMAX],
            l3_enc: [0; SAMPLES_PER_GRANULE],
        }
    }
}

/// Port of `gr_info` (l3side.h): side information and spectrum of
/// one granule and channel.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GrInfo {
    pub granule: GrGranule,
    pub huffman: GrHuffman,
    pub quant: GrQuant,
}

/// Port of `III_side_info_t` (l3side.h).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct IiiSideInfo {
    pub tt: [[GrInfo; 2]; 2],
    pub main_data_begin: i32,
    pub private_bits: i32,
    #[allow(non_snake_case)]
    pub resvDrain_pre: i32,
    #[allow(non_snake_case)]
    pub resvDrain_post: i32,
    pub scfsi: [[i32; 4]; 2],
}

// ------------------------------------------------------------------
// quantize_pvt.h (types/constants only; the extern tables
// nr_of_sfb_block/pretab/slen*_tab/sfBandIndex/pow43/adj43/pow20/
// ipow20 and the inline POW20/IPOW20/sfb_quant_step that read them
// belong to the quantize_pvt/takehiro modules)
// ------------------------------------------------------------------

/// Port of `IXMAX_VAL` (quantize_pvt.h).
pub const IXMAX_VAL: i32 = 8206;
/// Port of `PRECALC_SIZE` (quantize_pvt.h).
pub const PRECALC_SIZE: usize = (IXMAX_VAL + 2) as usize;
/// Port of `SCALEFAC_SCFSI` (quantize_pvt.h).
pub const SCALEFAC_SCFSI: i32 = -1;
/// Port of `SCALEFAC_ANY` (quantize_pvt.h).
pub const SCALEFAC_ANY: i32 = -2;
/// Port of `REGION0_COUNT_LIMIT` (quantize_pvt.h).
pub const REGION0_COUNT_LIMIT: i32 = 16;
/// Port of `REGION1_COUNT_LIMIT` (quantize_pvt.h).
pub const REGION1_COUNT_LIMIT: i32 = 8;
/// Port of `SWITCHED_REGION0_COUNT` (quantize_pvt.h).
pub const SWITCHED_REGION0_COUNT: i32 = 7;
/// Port of `GLOBAL_GAIN_UNITY` (quantize_pvt.h).
pub const GLOBAL_GAIN_UNITY: i32 = 210;
/// Port of `GLOBAL_GAIN_MAX` (quantize_pvt.h).
pub const GLOBAL_GAIN_MAX: i32 = 255;
/// Port of `Q_MAX` (quantize_pvt.h).
pub const Q_MAX: usize = 256 + 1;
/// Port of `Q_MAX2` (quantize_pvt.h).
pub const Q_MAX2: usize = 116;
/// Port of `LARGE_BITS` (quantize_pvt.h).
pub const LARGE_BITS: i32 = 100000;

/// Port of `calc_noise_result` (quantize_pvt.h).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CalcNoiseResult {
    pub over_noise: FLOAT,
    pub tot_noise: FLOAT,
    pub max_noise: FLOAT,
    pub over_count: i32,
    #[allow(non_snake_case)]
    pub over_SSD: i32,
    pub bits: i32,
}

/// Port of `calc_noise_data` (quantize_pvt.h): noise values computed
/// before, kept for reuse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalcNoiseData {
    pub global_gain: i32,
    pub sfb_count1: i32,
    pub step: [i32; SFBMAX],
    pub noise: [FLOAT; SFBMAX],
    pub noise_log: [FLOAT; SFBMAX],
}

impl Default for CalcNoiseData {
    fn default() -> Self {
        Self {
            global_gain: 0,
            sfb_count1: 0,
            step: [0; SFBMAX],
            noise: [0.0; SFBMAX],
            noise_log: [0.0; SFBMAX],
        }
    }
}

// ------------------------------------------------------------------
// psymodel.h (tuning constants only)
// ------------------------------------------------------------------

/// Port of `rpelev` (psymodel.h): pre-echo threshold rise limit.
#[allow(non_upper_case_globals)]
pub const rpelev: i32 = 2;
/// Port of `rpelev2` (psymodel.h).
#[allow(non_upper_case_globals)]
pub const rpelev2: i32 = 16;
/// Port of `DELBARK` (psymodel.h): partition band width in barks.
pub const DELBARK: f64 = 0.34;
/// Port of `VO_SCALE` (psymodel.h).
pub const VO_SCALE: f64 = 1.0 / (14752.0 * 14752.0) / (BLKSIZE as f64 / 2.0);
/// Port of `temporalmask_sustain_sec` (psymodel.h).
#[allow(non_upper_case_globals)]
pub const temporalmask_sustain_sec: f64 = 0.01;
/// Port of `NS_PREECHO_ATT0` (psymodel.h).
pub const NS_PREECHO_ATT0: f64 = 0.8;
/// Port of `NS_PREECHO_ATT1` (psymodel.h).
pub const NS_PREECHO_ATT1: f64 = 0.6;
/// Port of `NS_PREECHO_ATT2` (psymodel.h).
pub const NS_PREECHO_ATT2: f64 = 0.3;
/// Port of `NS_MSFIX` (psymodel.h).
pub const NS_MSFIX: f64 = 3.5;
/// Port of `NSATTACKTHRE` (psymodel.h).
pub const NSATTACKTHRE: f64 = 4.4;
/// Port of `NSATTACKTHRE_S` (psymodel.h); an integer literal in C.
pub const NSATTACKTHRE_S: i32 = 25;

// ------------------------------------------------------------------
// gain_analysis.h
// ------------------------------------------------------------------

/// Port of `Float_t` (gain_analysis.h): filtering sample type.
pub type FloatT = sample_t;

/// Port of `PINK_REF` (gain_analysis.h).
pub const PINK_REF: f64 = 64.82;
/// Port of `YULE_ORDER` (gain_analysis.h).
pub const YULE_ORDER: usize = 10;
/// Port of `BUTTER_ORDER` (gain_analysis.h).
pub const BUTTER_ORDER: usize = 2;
/// Port of `RMS_PERCENTILE` (gain_analysis.h).
pub const RMS_PERCENTILE: f64 = 0.95;
/// Port of `MAX_SAMP_FREQ` (gain_analysis.h).
pub const MAX_SAMP_FREQ: i64 = 48000;
/// Port of `RMS_WINDOW_TIME_NUMERATOR` (gain_analysis.h).
pub const RMS_WINDOW_TIME_NUMERATOR: i64 = 1;
/// Port of `RMS_WINDOW_TIME_DENOMINATOR` (gain_analysis.h).
pub const RMS_WINDOW_TIME_DENOMINATOR: i64 = 20;
/// Port of `STEPS_per_dB` (gain_analysis.h).
#[allow(non_upper_case_globals)]
pub const STEPS_per_dB: usize = 100;
/// Port of `MAX_dB` (gain_analysis.h).
#[allow(non_upper_case_globals)]
pub const MAX_dB: usize = 120;

/// Port of the anonymous gain-analysis result enum
/// (gain_analysis.h), as constants because C code compares them
/// against plain `int` returns.
pub const GAIN_NOT_ENOUGH_SAMPLES: i32 = -24601;
/// See [`GAIN_NOT_ENOUGH_SAMPLES`].
pub const GAIN_ANALYSIS_ERROR: i32 = 0;
/// See [`GAIN_NOT_ENOUGH_SAMPLES`].
pub const GAIN_ANALYSIS_OK: i32 = 1;
/// See [`GAIN_NOT_ENOUGH_SAMPLES`].
pub const INIT_GAIN_ANALYSIS_ERROR: i32 = 0;
/// See [`GAIN_NOT_ENOUGH_SAMPLES`].
pub const INIT_GAIN_ANALYSIS_OK: i32 = 1;

/// Port of `MAX_ORDER` (gain_analysis.h).
pub const MAX_ORDER: usize = if BUTTER_ORDER > YULE_ORDER {
    BUTTER_ORDER
} else {
    YULE_ORDER
};
/// Port of `MAX_SAMPLES_PER_WINDOW` (gain_analysis.h).
pub const MAX_SAMPLES_PER_WINDOW: usize =
    ((MAX_SAMP_FREQ * RMS_WINDOW_TIME_NUMERATOR) / RMS_WINDOW_TIME_DENOMINATOR + 1) as usize;

/// Port of `struct replaygain_data` / `replaygain_t`
/// (gain_analysis.h). The C pointer fields `linpre`/`lstep`/`lout`
/// (and right-channel twins) point into the `*buf` arrays at an
/// offset that moves as the filters run; they are stored here as
/// those offsets, so the buffers stay the single owner.
#[derive(Debug, Clone, PartialEq)]
#[allow(non_snake_case)]
pub struct ReplaygainData {
    /// Offset of C `linpre` into `linprebuf`.
    pub linpre: usize,
    /// Offset of C `lstep` into `lstepbuf`.
    pub lstep: usize,
    /// Offset of C `lout` into `loutbuf`.
    pub lout: usize,
    /// Offset of C `rinpre` into `rinprebuf`.
    pub rinpre: usize,
    /// Offset of C `rstep` into `rstepbuf`.
    pub rstep: usize,
    /// Offset of C `rout` into `routbuf`.
    pub rout: usize,
    /// C `long`.
    pub sampleWindow: i64,
    /// C `long`.
    pub totsamp: i64,
    pub lsum: f64,
    pub rsum: f64,
    pub linprebuf: [FloatT; MAX_ORDER * 2],
    pub lstepbuf: [FloatT; MAX_SAMPLES_PER_WINDOW + MAX_ORDER],
    pub loutbuf: [FloatT; MAX_SAMPLES_PER_WINDOW + MAX_ORDER],
    pub rinprebuf: [FloatT; MAX_ORDER * 2],
    pub rstepbuf: [FloatT; MAX_SAMPLES_PER_WINDOW + MAX_ORDER],
    pub routbuf: [FloatT; MAX_SAMPLES_PER_WINDOW + MAX_ORDER],
    pub freqindex: i32,
    #[allow(non_snake_case)]
    pub A: [u32; STEPS_per_dB * MAX_dB],
}

impl Default for ReplaygainData {
    fn default() -> Self {
        Self {
            linpre: 0,
            lstep: 0,
            lout: 0,
            rinpre: 0,
            rstep: 0,
            rout: 0,
            sampleWindow: 0,
            totsamp: 0,
            lsum: 0.0,
            rsum: 0.0,
            linprebuf: [0.0; MAX_ORDER * 2],
            lstepbuf: [0.0; MAX_SAMPLES_PER_WINDOW + MAX_ORDER],
            loutbuf: [0.0; MAX_SAMPLES_PER_WINDOW + MAX_ORDER],
            rinprebuf: [0.0; MAX_ORDER * 2],
            rstepbuf: [0.0; MAX_SAMPLES_PER_WINDOW + MAX_ORDER],
            routbuf: [0.0; MAX_SAMPLES_PER_WINDOW + MAX_ORDER],
            freqindex: 0,
            A: [0; STEPS_per_dB * MAX_dB],
        }
    }
}

/// Port of `replaygain_t` (gain_analysis.h).
pub type Replaygain = ReplaygainData;

// ------------------------------------------------------------------
// tables.h (the extern tables ht/t32l/t33l/largetbl/table23/
// table56/scfsi_band/bitrate_table/samplerate_table/
// full_bitrate_table belong to the tables module)
// ------------------------------------------------------------------

/// Port of `HTN` (tables.h): number of Huffman tables.
pub const HTN: usize = 34;

/// Port of `struct huffcodetab` (tables.h). The C pointers reference
/// static code tables; static slices replace them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Huffcodetab {
    pub xlen: u32,
    pub linmax: u32,
    pub table: &'static [u16],
    pub hlen: &'static [u8],
}

// ------------------------------------------------------------------
// fft.h / newmdct.h / quantize.h / bitstream.h / reservoir.h:
// function declarations only, no types or constants to port.
// ------------------------------------------------------------------

// ------------------------------------------------------------------
// fft_pvt.h (fht_pass_head is algorithm, belongs to the fft module)
// ------------------------------------------------------------------

/// Port of `TRI_SIZE` (fft_pvt.h): passes after the first, 1024=4^5.
pub const TRI_SIZE: usize = 5 - 1;

/// Port of `costab` (fft_pvt.h): cosine/sine of each pass rotation
/// step. Values copied digit for digit from C, hence the precision
/// allowance: trimming digits would still round to the same f32,
/// but the C text is the reference a reviewer diffs against.
#[allow(non_upper_case_globals, clippy::excessive_precision)]
pub const costab: [FLOAT; TRI_SIZE * 2] = [
    9.238795325112867e-01,
    3.826834323650898e-01,
    9.951847266721969e-01,
    9.801714032956060e-02,
    9.996988186962042e-01,
    2.454122852291229e-02,
    9.999811752826011e-01,
    6.135884649154475e-03,
];

// ------------------------------------------------------------------
// VbrTag.h (constants only)
// ------------------------------------------------------------------

/// Port of `FRAMES_FLAG` (VbrTag.h).
pub const FRAMES_FLAG: u32 = 0x0001;
/// Port of `BYTES_FLAG` (VbrTag.h).
pub const BYTES_FLAG: u32 = 0x0002;
/// Port of `TOC_FLAG` (VbrTag.h).
pub const TOC_FLAG: u32 = 0x0004;
/// Port of `VBR_SCALE_FLAG` (VbrTag.h).
pub const VBR_SCALE_FLAG: u32 = 0x0008;
/// Port of `NUMTOCENTRIES` (VbrTag.h).
pub const NUMTOCENTRIES: usize = 100;

// ------------------------------------------------------------------
// version.h (constants only)
// ------------------------------------------------------------------

/// Port of `LAME_URL` (version.h).
pub const LAME_URL: &str = "https://lame.sourceforge.io";
/// Port of `LAME_MAJOR_VERSION` (version.h).
pub const LAME_MAJOR_VERSION: i32 = 4;
/// Port of `LAME_MINOR_VERSION` (version.h).
pub const LAME_MINOR_VERSION: i32 = 1;
/// Port of `LAME_TYPE_VERSION` (version.h): 0 alpha, 1 beta,
/// 2 release.
pub const LAME_TYPE_VERSION: i32 = 1;
/// Port of `LAME_PATCH_VERSION` (version.h).
pub const LAME_PATCH_VERSION: i32 = 1;
/// Port of `LAME_ALPHA_VERSION` (version.h).
pub const LAME_ALPHA_VERSION: bool = LAME_TYPE_VERSION == 0;
/// Port of `LAME_BETA_VERSION` (version.h).
pub const LAME_BETA_VERSION: bool = LAME_TYPE_VERSION == 1;
/// Port of `LAME_RELEASE_VERSION` (version.h).
pub const LAME_RELEASE_VERSION: bool = LAME_TYPE_VERSION == 2;
/// Port of `PSY_MAJOR_VERSION` (version.h).
pub const PSY_MAJOR_VERSION: i32 = 1;
/// Port of `PSY_MINOR_VERSION` (version.h).
pub const PSY_MINOR_VERSION: i32 = 0;
/// Port of `PSY_ALPHA_VERSION` (version.h).
pub const PSY_ALPHA_VERSION: i32 = 0;
/// Port of `PSY_BETA_VERSION` (version.h).
pub const PSY_BETA_VERSION: i32 = 0;
/// Port of `LAME_PATCH_LEVEL_STRING` (version.h), beta branch.
pub const LAME_PATCH_LEVEL_STRING: &str = " beta 1";
/// Port of `LAME_VERSION_STRING` (version.h).
pub const LAME_VERSION_STRING: &str = "4.1 beta 1";

// ------------------------------------------------------------------
// lame_global_flags.h
// ------------------------------------------------------------------

/// Port of `flame_params_t` (lame_global_flags.h): FLAME quantizer
/// options, see `lame_set_flame_option()`. Field comments are the
/// C ones, kept where they carry meaning.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FlameParams {
    pub enabled: i32,
    pub lookahead: i32,
    pub p: f32,
    pub alpha: f32,
    pub tilt: f32,
    pub kappa: f32,
    pub hole_db: f32,
    pub hole_p: f32,
    pub tau: f32,
    pub rho1: f32,
    pub rho2: f32,
    pub endval: f32,
    pub ptstep: f32,
    pub fine: f32,
    pub gdown: i32,
    pub gup: i32,
    pub iters: i32,
    pub mask_blend: f32,
    pub mask_tonal: f32,
    pub mask_up: f32,
    pub mask_lo: f32,
    pub hf_offset: f32,
    pub side_mask: f32,
    pub hf_rolloff: f32,
    pub stereo_hf: f32,
    pub stereo_p_hi: f32,
    pub p_hi: f32,
    pub alpha_band: f32,
    pub hyst: f32,
    pub nn_scale: f32,
    pub mus_nn_scale: f32,
    pub hole_lam_cap: f32,
    pub side_kappa: f32,
    pub side_hfcap: f32,
    pub rdoq: i32,
    pub sf_polish: i32,
    pub reset_frame: i32,
    pub scfsi: i32,
    pub verbose: i32,
    /// Balance-gated energy-preserving HF side folding start sfb
    /// (0=off, e.g. 15).
    pub side_cut: i32,
    /// Frequency-ramped diffuse count1 air strength from sfb 17
    /// (0=off).
    pub air_mono: f32,
    /// Extend diffuse HF coding to both channels, starting at long
    /// sfb 14.
    pub stereo_air: i32,
    /// Override diffuse count1 air energy target fraction
    /// (0=default).
    pub air_target: f32,
    /// Dynamic count1 4-tuple quad-packing bias (0=default).
    pub quad_bias: f32,
    /// Short-block HF diffuse count1 air strength for sfb>=9 (0=off).
    pub short_air: f32,
    /// Pass 2b exact RDOQ 0->1 quad-completion inside active HF
    /// count1 quads.
    pub c1_fill: i32,
    /// sfb21 distortion weight multiplier (0=1.0 unchanged).
    pub sfb21_w: f32,
    /// Frequency above which msfix smoothly relaxes (0=flat).
    pub msfix_hi_hz: f32,
    /// 1=true RDO MS vs LR frame selection; 2=+LR-frame HF side
    /// folding.
    pub rdo_ms: i32,
    /// RDO MS vs LR bias: pick LR if J_LR * ms_bias < J_MS (0->1.0).
    pub ms_bias: f32,
    /// 0..1 blend from Bark width to Glasberg-Moore ERB width.
    pub erb_mix: f32,
    /// Smooth Gaussian dB emphasis centered at 2.5 kHz (1-5 kHz).
    pub mid_boost: f32,
    /// 1=compute virtual M/S stereo ratio for NN on LR frames.
    pub lr_side_nn: i32,
    /// 1=allow balance-gated HF side folding on START/STOP blocks.
    pub start_stop_fold: i32,
    /// 1=enable Pass 1-3 RDOQ on SHORT_TYPE granules.
    pub short_rdoq: i32,
    /// 1=joint gr0/gr1 sf_polish on shared scfsi bands.
    pub scfsi_polish: i32,
    /// 1=ISO/IEC 11172-3 mixed_block_flag=1 on MPEG-1 transients.
    pub mixed_blocks: i32,
    /// 1-5 kHz (sfb 5..16) envelope-preservation env_beta strength.
    pub mid_env: f32,
    /// 0=flat mid_env, 1=(1-0.5*ton)*mid_env, 2=ton*mid_env.
    pub mid_env_mode: i32,
    /// Side-channel 1-5 kHz hole penalty gated on wide stereo.
    pub side_kappa_mid: f32,
    /// BMLD cb_mld multiplier in psymodel.c (0->1.0).
    pub mld_scale: f32,
    /// PE ratio for MS vs LR in choose_mode_ext (0->1.00).
    pub ms_pe_ratio: f32,
    /// Wave 3 residual neural controller scale (default 0 -> 1.0
    /// when active, <0 -> off).
    pub w3_scale: f32,
}

/// Port of `enum short_block_e` / `short_block_t`
/// (lame_global_flags.h). `Default` is the calloc value 0
/// (`short_block_allowed`); `lame_init` sets `short_block_not_set`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum ShortBlock {
    short_block_not_set = -1,
    #[default]
    short_block_allowed = 0,
    short_block_coupled = 1,
    short_block_dispensed = 2,
    short_block_forced = 3,
}

/// The anonymous bitfield struct `podcast_option_set` inside
/// `lame_global_struct` (lame_global_flags.h): which podcast
/// options were explicitly set. Bitfields become `bool` fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PodcastOptionSet {
    pub cbr_keep_bit_budget: bool,
    pub noise_shaping_amp: bool,
    pub near_mono_side_reduction: bool,
    pub quant_comp: bool,
    pub lowpassfreq: bool,
    pub lowpasswidth: bool,
    pub hf_masking_cap_db: bool,
    pub hf_masking_cap_freq: bool,
    pub attackthre: bool,
    pub msfix: bool,
}

/// The anonymous `report` struct inside `lame_global_struct`
/// (lame_global_flags.h): message/debug/error callbacks.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReportFunctions {
    pub msgf: Option<LameReportFunction>,
    pub debugf: Option<LameReportFunction>,
    pub errorf: Option<LameReportFunction>,
}

/// The anonymous bitfield struct `asm_optimizations` inside
/// `lame_global_struct` (lame_global_flags.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AsmOptimizationFlags {
    pub sse: bool,
    pub avx2: bool,
}

/// Port of `struct lame_global_struct` (lame_global_flags.h):
/// control parameters set by the user. `Default` is the calloc
/// state; `lame_init` applies the real defaults.
#[derive(Debug, Clone, Default)]
#[allow(non_snake_case)]
pub struct LameGlobalStruct {
    pub class_id: u32,
    pub lame_allocated_gfp: i32,
    /// C `unsigned long` (LP64 in the reference build).
    pub num_samples: u64,
    pub num_channels: i32,
    pub samplerate_in: i32,
    pub samplerate_out: i32,
    pub scale: f32,
    pub scale_left: f32,
    pub scale_right: f32,
    pub analysis: i32,
    pub write_lame_tag: i32,
    pub decode_only: i32,
    pub quality: i32,
    pub mode: MpegMode,
    pub force_ms: i32,
    pub free_format: i32,
    pub findReplayGain: i32,
    pub decode_on_the_fly: i32,
    pub write_id3tag_automatic: i32,
    pub nogap_total: i32,
    pub nogap_current: i32,
    pub substep_shaping: i32,
    pub noise_shaping: i32,
    pub subblock_gain: i32,
    pub use_best_huffman: i32,
    pub brate: i32,
    pub compression_ratio: f32,
    pub copyright: i32,
    pub original: i32,
    pub extension: i32,
    pub emphasis: i32,
    pub error_protection: i32,
    pub strict_ISO: i32,
    pub disable_reservoir: i32,
    pub quant_comp: i32,
    pub quant_comp_short: i32,
    pub experimentalY: i32,
    pub experimentalZ: i32,
    pub exp_nspsytune: i32,
    pub preset: i32,
    #[allow(non_snake_case)]
    pub VBR: VbrMode,
    #[allow(non_snake_case)]
    pub VBR_q_frac: f32,
    #[allow(non_snake_case)]
    pub VBR_q: i32,
    #[allow(non_snake_case)]
    pub VBR_mean_bitrate_kbps: i32,
    #[allow(non_snake_case)]
    pub VBR_min_bitrate_kbps: i32,
    #[allow(non_snake_case)]
    pub VBR_max_bitrate_kbps: i32,
    #[allow(non_snake_case)]
    pub VBR_hard_min: i32,
    pub lowpassfreq: i32,
    pub highpassfreq: i32,
    pub lowpasswidth: i32,
    pub highpasswidth: i32,
    pub maskingadjust: f32,
    pub maskingadjust_short: f32,
    #[allow(non_snake_case)]
    pub ATHonly: i32,
    #[allow(non_snake_case)]
    pub ATHshort: i32,
    pub noATH: i32,
    #[allow(non_snake_case)]
    pub ATHtype: i32,
    #[allow(non_snake_case)]
    pub ATHcurve: f32,
    #[allow(non_snake_case)]
    pub ATH_lower_db: f32,
    pub athaa_type: i32,
    pub athaa_sensitivity: f32,
    pub short_blocks: ShortBlock,
    pub useTemporal: i32,
    pub interChRatio: f32,
    pub msfix: f32,
    pub tune: i32,
    pub tune_value_a: f32,
    pub attackthre: f32,
    pub attackthre_s: f32,
    /// Forecast extensions.
    pub hf_masking_cap_db: f32,
    pub hf_masking_cap_freq: f32,
    pub near_mono_side_reduction: i32,
    pub cbr_keep_bit_budget: i32,
    pub flame: FlameParams,
    /// Explicit per-instance overrides, including zero.
    pub flame_option_set: FlameParams,
    pub podcast_option_set: PodcastOptionSet,
    /// -1 = from quality.
    pub noise_shaping_amp: i32,
    pub report: ReportFunctions,
    /// C `lame_internal_flags *internal_flags`.
    pub internal_flags: Option<Box<LameInternalFlags>>,
    pub asm_optimizations: AsmOptimizationFlags,
    pub vector_routines_request: i32,
}

// ------------------------------------------------------------------
// util.h
// ------------------------------------------------------------------

/// Port of `FALSE` (util.h).
pub const FALSE: i32 = 0;
/// Port of `TRUE` (util.h).
pub const TRUE: i32 = 1;
/// Port of `MAX_U_32_NUM` (util.h).
pub const MAX_U_32_NUM: u32 = u32::MAX;
/// Port of `PI` (util.h), the double `M_PI` value.
pub const PI: f64 = std::f64::consts::PI;
/// Port of `LOG2` (util.h): actually ln(2), `M_LN2`.
pub const LOG2: f64 = std::f64::consts::LN_2;
/// Port of `LOG10` (util.h): actually ln(10), `M_LN10`.
pub const LOG10: f64 = std::f64::consts::LN_10;
/// Port of `SQRT2` (util.h), `M_SQRT2`.
pub const SQRT2: f64 = std::f64::consts::SQRT_2;
/// Port of `CRC16_POLYNOMIAL` (util.h).
pub const CRC16_POLYNOMIAL: i32 = 0x8005;
/// Port of `MAX_BITS_PER_CHANNEL` (util.h).
pub const MAX_BITS_PER_CHANNEL: i32 = 4095;
/// Port of `MAX_BITS_PER_GRANULE` (util.h).
pub const MAX_BITS_PER_GRANULE: i32 = 7680;
/// Port of `MAX_FREE_FORMAT_KBPS` (util.h).
pub const MAX_FREE_FORMAT_KBPS: i32 = 640;
/// Port of `MAX_INPUT_SCALE` (util.h): 2^12.
pub const MAX_INPUT_SCALE: f32 = 4096.0;
/// Port of `BUFFER_SIZE` (util.h).
pub const BUFFER_SIZE: usize = LAME_MAXMP3BUFFER as usize;

/// Port of the `Min(A, B)` macro (util.h). The macro evaluates its
/// arguments twice and works for any ordered type; this generic
/// form keeps the comparison (and NaN behaviour) identical.
#[allow(non_snake_case)]
pub fn Min<T: PartialOrd + Copy>(a: T, b: T) -> T {
    if a < b {
        a
    } else {
        b
    }
}

/// Port of the `Max(A, B)` macro (util.h).
#[allow(non_snake_case)]
pub fn Max<T: PartialOrd + Copy>(a: T, b: T) -> T {
    if a > b {
        a
    } else {
        b
    }
}

/// Port of `struct bit_stream_struc` / `Bit_stream_struc` (util.h).
/// C `unsigned char *buf` plus `buf_size` becomes an owning `Vec`;
/// `buf_size` is kept because C code reads it separately.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BitStreamStruc {
    pub buf: Vec<u8>,
    pub buf_size: i32,
    pub totbit: i32,
    pub buf_byte_idx: i32,
    pub buf_bit_idx: i32,
}

/// Port of `VBR_seek_info_t` (util.h). C `int *bag` becomes an
/// owning `Vec`; `size` is kept because C code reads it separately.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[allow(non_snake_case)]
pub struct VbrSeekInfo {
    pub bag: Vec<i32>,
    pub nBytesWritten: u64,
    pub sum: i32,
    pub seen: i32,
    pub want: i32,
    pub pos: i32,
    pub size: i32,
    pub nVbrNumFrames: u32,
    pub TotalFrameSize: u32,
}

/// Port of `ATH_t` (util.h): absolute-threshold-of-hearing settings
/// and tables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ath {
    pub use_adjust: i32,
    pub aa_sensitivity_p: FLOAT,
    pub adjust_factor: FLOAT,
    pub adjust_limit: FLOAT,
    pub decay: FLOAT,
    pub floor: FLOAT,
    pub l: [FLOAT; SBMAX_l],
    pub s: [FLOAT; SBMAX_s],
    pub psfb21: [FLOAT; PSFB21],
    pub psfb12: [FLOAT; PSFB12],
    pub cb_l: [FLOAT; CBANDS],
    pub cb_s: [FLOAT; CBANDS],
    pub eql_w: [FLOAT; BLKSIZE / 2],
}

impl Default for Ath {
    fn default() -> Self {
        Self {
            use_adjust: 0,
            aa_sensitivity_p: 0.0,
            adjust_factor: 0.0,
            adjust_limit: 0.0,
            decay: 0.0,
            floor: 0.0,
            l: [0.0; SBMAX_l],
            s: [0.0; SBMAX_s],
            psfb21: [0.0; PSFB21],
            psfb12: [0.0; PSFB12],
            cb_l: [0.0; CBANDS],
            cb_s: [0.0; CBANDS],
            eql_w: [0.0; BLKSIZE / 2],
        }
    }
}

/// Port of `PsyConst_CB2SB_t` (util.h): constant psychoacoustic
/// tables for one block type. C `FLOAT *s3` (spreading function,
/// allocated `CBANDS * CBANDS`) becomes an owning `Vec`.
#[derive(Debug, Clone, PartialEq)]
pub struct PsyConstCb2sb {
    pub masking_lower: [FLOAT; CBANDS],
    pub minval: [FLOAT; CBANDS],
    pub rnumlines: [FLOAT; CBANDS],
    pub mld_cb: [FLOAT; CBANDS],
    /// C `FLOAT mld[Max(SBMAX_l, SBMAX_s)]`.
    pub mld: [FLOAT; SBMAX_l],
    pub bo_weight: [FLOAT; SBMAX_l],
    pub attack_threshold: FLOAT,
    pub s3ind: [[i32; 2]; CBANDS],
    pub numlines: [i32; CBANDS],
    pub bm: [i32; SBMAX_l],
    pub bo: [i32; SBMAX_l],
    pub npart: i32,
    pub n_sb: i32,
    pub s3: Vec<FLOAT>,
}

impl Default for PsyConstCb2sb {
    fn default() -> Self {
        Self {
            masking_lower: [0.0; CBANDS],
            minval: [0.0; CBANDS],
            rnumlines: [0.0; CBANDS],
            mld_cb: [0.0; CBANDS],
            mld: [0.0; SBMAX_l],
            bo_weight: [0.0; SBMAX_l],
            attack_threshold: 0.0,
            s3ind: [[0; 2]; CBANDS],
            numlines: [0; CBANDS],
            bm: [0; SBMAX_l],
            bo: [0; SBMAX_l],
            npart: 0,
            n_sb: 0,
            s3: Vec::new(),
        }
    }
}

/// Port of `PsyConst_t` (util.h): constant psychoacoustic tables
/// for long and short blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct PsyConst {
    pub window: [FLOAT; BLKSIZE],
    pub window_s: [FLOAT; BLKSIZE_s / 2],
    pub l: PsyConstCb2sb,
    pub s: PsyConstCb2sb,
    pub l_to_s: PsyConstCb2sb,
    pub attack_threshold: [FLOAT; 4],
    pub decay: FLOAT,
    pub force_short_block_calc: i32,
}

impl Default for PsyConst {
    fn default() -> Self {
        Self {
            window: [0.0; BLKSIZE],
            window_s: [0.0; BLKSIZE_s / 2],
            l: PsyConstCb2sb::default(),
            s: PsyConstCb2sb::default(),
            l_to_s: PsyConstCb2sb::default(),
            attack_threshold: [0.0; 4],
            decay: 0.0,
            force_short_block_calc: 0,
        }
    }
}

/// Port of `PsyStateVar_t` (util.h).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsyStateVar {
    pub nb_l1: [[FLOAT; CBANDS]; 4],
    pub nb_l2: [[FLOAT; CBANDS]; 4],
    pub nb_s1: [[FLOAT; CBANDS]; 4],
    pub nb_s2: [[FLOAT; CBANDS]; 4],
    pub thm: [IiiPsyXmin; 4],
    pub en: [IiiPsyXmin; 4],
    pub loudness_sq_save: [FLOAT; 2],
    pub tot_ener: [FLOAT; 4],
    pub last_en_subshort: [[FLOAT; 9]; 4],
    pub last_attacks: [i32; 4],
    pub blocktype_old: [i32; 2],
}

impl Default for PsyStateVar {
    fn default() -> Self {
        Self {
            nb_l1: [[0.0; CBANDS]; 4],
            nb_l2: [[0.0; CBANDS]; 4],
            nb_s1: [[0.0; CBANDS]; 4],
            nb_s2: [[0.0; CBANDS]; 4],
            thm: [IiiPsyXmin::default(); 4],
            en: [IiiPsyXmin::default(); 4],
            loudness_sq_save: [0.0; 2],
            tot_ener: [0.0; 4],
            last_en_subshort: [[0.0; 9]; 4],
            last_attacks: [0; 4],
            blocktype_old: [0; 2],
        }
    }
}

/// Port of `PsyResult_t` (util.h).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PsyResult {
    pub loudness_sq: [[FLOAT; 2]; 2],
}

/// Port of `BPC` (util.h): maximum number of filter convolution
/// windows to precompute.
pub const BPC: usize = 320;
/// Port of `RESAMPLE_FILTER_LENGTH` (util.h).
pub const RESAMPLE_FILTER_LENGTH: usize = 31;
/// Port of `RESAMPLE_HELD_INPUT` (util.h).
pub const RESAMPLE_HELD_INPUT: usize = RESAMPLE_FILTER_LENGTH + 2;
/// Port of `MAX_UPSAMPLING_RATIO` (util.h).
pub const MAX_UPSAMPLING_RATIO: i32 = 128;
/// Port of `MAX_HEADER_BUF` (util.h).
pub const MAX_HEADER_BUF: usize = 512;
/// Port of `MAX_HEADER_LEN` (util.h).
pub const MAX_HEADER_LEN: usize = 40;
/// Port of `MFSIZE` (util.h).
pub const MFSIZE: usize = (3 * 1152 + ENCDELAY - MDCTDELAY) as usize;
/// Port of `MFBUF_SLIDE_FRAMES` (util.h).
pub const MFBUF_SLIDE_FRAMES: usize = 4;
/// Port of `MFBUF_SIZE` (util.h).
pub const MFBUF_SIZE: usize = MFSIZE + MFBUF_SLIDE_FRAMES * 1152;

/// The anonymous `header` entry struct inside `EncStateVar_t`
/// (util.h): a frame header waiting for its stream position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeaderEntry {
    pub write_timing: i32,
    pub ptr: i32,
    pub buf: [u8; MAX_HEADER_LEN],
}

impl Default for HeaderEntry {
    fn default() -> Self {
        Self {
            write_timing: 0,
            ptr: 0,
            buf: [0; MAX_HEADER_LEN],
        }
    }
}

/// Port of `EncStateVar_t` (util.h): encoder state. C heap pointers
/// (`inbuf_old`, `blackfilt`, `in_buffer_0/1`) become owning
/// `Vec`s; `blackfilt` entries are `None` until precomputed.
#[derive(Debug, Clone, PartialEq)]
#[allow(non_snake_case)]
pub struct EncStateVar {
    pub sb_sample: [[[[FLOAT; SBLIMIT]; 18]; 2]; 2],
    pub amp_filter: [FLOAT; 32],
    pub itime: [f64; 2],
    pub inbuf_old: [Vec<sample_t>; 2],
    pub blackfilt: [Option<Vec<sample_t>>; 2 * BPC + 1],
    pub pefirbuf: [FLOAT; 19],
    pub frac_SpF: i32,
    pub slot_lag: i32,
    pub header: [HeaderEntry; MAX_HEADER_BUF],
    pub h_ptr: i32,
    pub w_ptr: i32,
    pub ancillary_flag: i32,
    pub ResvSize: i32,
    pub ResvMax: i32,
    pub in_buffer_0: Vec<sample_t>,
    pub in_buffer_1: Vec<sample_t>,
    pub in_buffer_nsamples: i32,
    pub mfbuf: [[sample_t; MFBUF_SIZE]; 2],
    pub mf_samples_to_encode: i32,
    pub mf_size: i32,
    pub mf_start: i32,
    pub internal_error: i32,
}

impl Default for EncStateVar {
    fn default() -> Self {
        Self {
            sb_sample: [[[[0.0; SBLIMIT]; 18]; 2]; 2],
            amp_filter: [0.0; 32],
            itime: [0.0; 2],
            inbuf_old: [Vec::new(), Vec::new()],
            blackfilt: std::array::from_fn(|_| None),
            pefirbuf: [0.0; 19],
            frac_SpF: 0,
            slot_lag: 0,
            header: std::array::from_fn(|_| HeaderEntry::default()),
            h_ptr: 0,
            w_ptr: 0,
            ancillary_flag: 0,
            ResvSize: 0,
            ResvMax: 0,
            in_buffer_0: Vec::new(),
            in_buffer_1: Vec::new(),
            in_buffer_nsamples: 0,
            mfbuf: [[0.0; MFBUF_SIZE]; 2],
            mf_samples_to_encode: 0,
            mf_size: 0,
            mf_start: 0,
            internal_error: 0,
        }
    }
}

/// Port of `EncResult_t` (util.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EncResult {
    pub bitrate_channelmode_hist: [[i32; 4 + 1]; 16],
    pub bitrate_blocktype_hist: [[i32; 4 + 1 + 1]; 16],
    pub bitrate_index: i32,
    pub frame_number: i32,
    pub padding: i32,
    pub mode_ext: i32,
    pub encoder_delay: i32,
    pub encoder_padding: i32,
}

/// Port of `enum substep_shaping_bits` (util.h). The field that
/// holds these (`QntStateVar::substep_shaping`) is a plain `int`
/// in C, so this enum is the named-constant vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum SubstepShapingBits {
    SUBSTEP_TRUNCATE = 1,
    SUBSTEP_HALF_STEP = 2,
    SUBSTEP_SHORT_BLOCKS = 4,
    SUBSTEP_USER_BITS = 0x7f,
    SUBSTEP_RESV_FULL = 0x80,
}

/// Port of `enum noise_shaping_amp_mode` (util.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum NoiseShapingAmpMode {
    #[default]
    NS_AMP_ISO = 0,
    NS_AMP_HALF_DB = 1,
    NS_AMP_ONE_BAND = 2,
}

/// Port of `QntStateVar_t` (util.h).
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(non_snake_case)]
pub struct QntStateVar {
    pub longfact: [FLOAT; SBMAX_l],
    pub shortfact: [FLOAT; SBMAX_s],
    pub masking_lower: FLOAT,
    pub mask_adjust: FLOAT,
    pub mask_adjust_short: FLOAT,
    pub OldValue: [i32; 2],
    pub CurrentStep: [i32; 2],
    pub pseudohalf: [i32; SFBMAX],
    pub sfb21_extra: i32,
    /// Bits of [`SubstepShapingBits`].
    pub substep_shaping: i32,
    /// C `char[SAMPLES_PER_GRANULE]`, used as boolean flags.
    pub bv_scf: [u8; SAMPLES_PER_GRANULE],
}

impl Default for QntStateVar {
    fn default() -> Self {
        Self {
            longfact: [0.0; SBMAX_l],
            shortfact: [0.0; SBMAX_s],
            masking_lower: 0.0,
            mask_adjust: 0.0,
            mask_adjust_short: 0.0,
            OldValue: [0; 2],
            CurrentStep: [0; 2],
            pseudohalf: [0; SFBMAX],
            sfb21_extra: 0,
            substep_shaping: 0,
            bv_scf: [0; SAMPLES_PER_GRANULE],
        }
    }
}

/// Port of `RpgStateVar_t` (util.h).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RpgStateVar {
    pub rgdata: Option<Box<ReplaygainData>>,
}

/// Port of `RpgResult_t` (util.h).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[allow(non_snake_case)]
pub struct RpgResult {
    pub noclipScale: FLOAT,
    pub PeakSample: sample_t,
    pub RadioGain: i32,
    pub noclipGainChange: i32,
}

/// Port of `SessionConfig_t` (util.h): the resolved configuration
/// `lame_init_params` derives from the user flags.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(non_snake_case)]
pub struct SessionConfig {
    pub version: i32,
    pub samplerate_index: i32,
    pub sideinfo_len: i32,
    pub noise_shaping: i32,
    pub subblock_gain: i32,
    pub use_best_huffman: i32,
    /// `enum noise_shaping_amp_mode` value, kept `int` as in C.
    pub noise_shaping_amp: i32,
    pub noise_shaping_stop: i32,
    pub full_outer_loop: i32,
    pub lowpassfreq: i32,
    pub highpassfreq: i32,
    pub samplerate_in: i32,
    pub samplerate_out: i32,
    pub channels_in: i32,
    pub channels_out: i32,
    pub mode_gr: i32,
    pub force_ms: i32,
    pub quant_comp: i32,
    pub quant_comp_short: i32,
    pub use_temporal_masking_effect: i32,
    pub use_safe_joint_stereo: i32,
    pub preset: i32,
    pub vbr: VbrMode,
    pub vbr_avg_bitrate_kbps: i32,
    pub vbr_min_bitrate_index: i32,
    pub vbr_max_bitrate_index: i32,
    pub avg_bitrate: i32,
    pub enforce_min_bitrate: i32,
    pub findReplayGain: i32,
    pub findPeakSample: i32,
    pub decode_on_the_fly: i32,
    pub analysis: i32,
    pub disable_reservoir: i32,
    pub buffer_constraint: i32,
    pub free_format: i32,
    pub write_lame_tag: i32,
    pub error_protection: i32,
    pub copyright: i32,
    pub original: i32,
    pub extension: i32,
    pub emphasis: i32,
    pub mode: MpegMode,
    pub short_blocks: ShortBlock,
    pub interChRatio: f32,
    pub msfix: f32,
    pub hf_masking_cap: f32,
    pub hf_masking_cap_freq: f32,
    pub near_mono_side_reduction: i32,
    pub cbr_keep_bit_budget: i32,
    pub flame: FlameParams,
    #[allow(non_snake_case)]
    pub ATH_offset_db: f32,
    #[allow(non_snake_case)]
    pub ATH_offset_factor: f32,
    #[allow(non_snake_case)]
    pub ATHcurve: f32,
    #[allow(non_snake_case)]
    pub ATHtype: i32,
    #[allow(non_snake_case)]
    pub ATHonly: i32,
    #[allow(non_snake_case)]
    pub ATHshort: i32,
    pub noATH: i32,
    #[allow(non_snake_case)]
    pub ATHfixpoint: f32,
    pub adjust_alto_db: f32,
    pub adjust_bass_db: f32,
    pub adjust_treble_db: f32,
    pub adjust_sfb21_db: f32,
    pub compression_ratio: f32,
    pub lowpass1: FLOAT,
    pub lowpass2: FLOAT,
    pub highpass1: FLOAT,
    pub highpass2: FLOAT,
    pub pcm_transform: [[FLOAT; 2]; 2],
    pub minval: FLOAT,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            version: 0,
            samplerate_index: 0,
            sideinfo_len: 0,
            noise_shaping: 0,
            subblock_gain: 0,
            use_best_huffman: 0,
            noise_shaping_amp: 0,
            noise_shaping_stop: 0,
            full_outer_loop: 0,
            lowpassfreq: 0,
            highpassfreq: 0,
            samplerate_in: 0,
            samplerate_out: 0,
            channels_in: 0,
            channels_out: 0,
            mode_gr: 0,
            force_ms: 0,
            quant_comp: 0,
            quant_comp_short: 0,
            use_temporal_masking_effect: 0,
            use_safe_joint_stereo: 0,
            preset: 0,
            vbr: VbrMode::default(),
            vbr_avg_bitrate_kbps: 0,
            vbr_min_bitrate_index: 0,
            vbr_max_bitrate_index: 0,
            avg_bitrate: 0,
            enforce_min_bitrate: 0,
            findReplayGain: 0,
            findPeakSample: 0,
            decode_on_the_fly: 0,
            analysis: 0,
            disable_reservoir: 0,
            buffer_constraint: 0,
            free_format: 0,
            write_lame_tag: 0,
            error_protection: 0,
            copyright: 0,
            original: 0,
            extension: 0,
            emphasis: 0,
            mode: MpegMode::default(),
            short_blocks: ShortBlock::default(),
            interChRatio: 0.0,
            msfix: 0.0,
            hf_masking_cap: 0.0,
            hf_masking_cap_freq: 0.0,
            near_mono_side_reduction: 0,
            cbr_keep_bit_budget: 0,
            flame: FlameParams::default(),
            ATH_offset_db: 0.0,
            ATH_offset_factor: 0.0,
            ATHcurve: 0.0,
            ATHtype: 0,
            ATHonly: 0,
            ATHshort: 0,
            noATH: 0,
            ATHfixpoint: 0.0,
            adjust_alto_db: 0.0,
            adjust_bass_db: 0.0,
            adjust_treble_db: 0.0,
            adjust_sfb21_db: 0.0,
            compression_ratio: 0.0,
            lowpass1: 0.0,
            lowpass2: 0.0,
            highpass1: 0.0,
            highpass2: 0.0,
            pcm_transform: [[0.0; 2]; 2],
            minval: 0.0,
        }
    }
}

/// Port of `vector_impl_t` (util.h): which set of vector routines
/// the encoder runs, ordered by capability. All architecture tiers
/// are present unconditionally (C selects them per target); the
/// selection logic in the util module decides what a machine
/// offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum VectorImpl {
    #[default]
    VECTOR_IMPL_NONE = 0,
    VECTOR_IMPL_SSE2 = 1,
    VECTOR_IMPL_AVX2 = 2,
    VECTOR_IMPL_AVX512 = 3,
    VECTOR_IMPL_NEON = 4,
}

/// Port of `VECTOR_IMPL_AUTO` (util.h).
pub const VECTOR_IMPL_AUTO: i32 = -1;
/// Port of `VECTOR_IMPL_NAME_MAX` (util.h).
pub const VECTOR_IMPL_NAME_MAX: usize = 32;
/// Port of `LAME_ID` (util.h).
pub const LAME_ID: u32 = 0xFFF8_8E3B;

/// Port of `struct id3tag_spec` (id3tag.h). ID3 tagging is outside
/// this port's scope (see PORTING.md); the struct exists because
/// `LameInternalFlags` embeds it. C `char *` fields become
/// `Option<String>`, `unsigned char *albumart` an owning `Vec`,
/// and the `FrameDataNode` list heads are dropped with the rest of
/// the ID3 writer.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Id3tagSpec {
    pub flags: u32,
    pub year: i32,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub comment: Option<String>,
    pub track_id3v1: i32,
    pub genre_id3v1: i32,
    pub albumart: Option<Vec<u8>>,
    pub albumart_size: u32,
    pub padding_size: u32,
    pub albumart_mimetype: i32,
    pub language: [u8; 4],
}

/// The anonymous bitfield struct `CPU_features` inside
/// `lame_internal_flags` (util.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(non_snake_case)]
pub struct CpuFeatures {
    pub SSE2: bool,
    pub AVX2: bool,
    pub AVX512: bool,
    pub NEON: bool,
    pub _unused: u32,
}

/// C `int (*choose_table)(const int *ix, const int *end, int *s)`
/// (util.h); the end pointer is folded into the slice.
pub type ChooseTableFn = fn(&[i32], &mut i32) -> i32;

/// C `void (*fft_fht)(FLOAT *, int)` (util.h).
pub type FftFhtFn = fn(&mut [FLOAT], i32);

/// C `void (*init_xrpow_core)(gr_info *, FLOAT[576], int, FLOAT *)`
/// (util.h).
pub type InitXrpowCoreFn = fn(&mut GrInfo, &mut [FLOAT; SAMPLES_PER_GRANULE], i32, &mut FLOAT);

/// Port of `struct lame_internal_flags` (util.h): all internal
/// encoder state. `Default` is the calloc state.
#[derive(Debug, Clone, Default)]
#[allow(non_snake_case)]
pub struct LameInternalFlags {
    /// C `unsigned long` (LP64 in the reference build).
    pub class_id: u64,
    /// C `void *flame`: FLAME lookahead state (`fq_state`,
    /// flame_quant.h).
    pub flame: Option<Box<crate::flame_quant::FqState>>,
    pub flame_skip_output: i32,
    /// C `const III_psy_ratio (*flame_masking_ms)[2]`, indexed
    /// [granule][channel] by the FLAME code.
    pub flame_masking_ms: Option<Box<[[IiiPsyRatio; 2]; 2]>>,
    /// C `const III_psy_ratio (*flame_masking_lr)[2]`.
    pub flame_masking_lr: Option<Box<[[IiiPsyRatio; 2]; 2]>>,
    /// C `const FLOAT *flame_ms_ener_ratio`: per-granule side/mid
    /// energy ratio.
    pub flame_ms_ener_ratio: Vec<FLOAT>,
    pub lame_init_params_successful: i32,
    pub lame_encode_frame_init: i32,
    pub iteration_init_init: i32,
    pub fill_buffer_resample_init: i32,
    pub cfg: SessionConfig,
    pub nMusicCRC: u16,
    pub _unused: u16,
    pub bs: BitStreamStruc,
    pub l3_side: IiiSideInfo,
    pub scalefac_band: ScalefacStruct,
    pub sv_psy: PsyStateVar,
    pub ov_psy: PsyResult,
    pub vector_impl: VectorImpl,
    pub sv_enc: EncStateVar,
    pub ov_enc: EncResult,
    pub sv_qnt: QntStateVar,
    #[allow(non_snake_case)]
    pub CPU_features: CpuFeatures,
    pub sv_rpg: RpgStateVar,
    pub ov_rpg: RpgResult,
    pub tag_spec: Id3tagSpec,
    #[allow(non_snake_case)]
    pub VBR_seek_table: VbrSeekInfo,
    #[allow(non_snake_case)]
    pub ATH: Option<Box<Ath>>,
    pub cd_psy: Option<Box<PsyConst>>,
    pub pinfo: Option<Box<PlottingData>>,
    pub hip: HipT,
    pub choose_table: Option<ChooseTableFn>,
    pub fft_fht: Option<FftFhtFn>,
    pub init_xrpow_core: Option<InitXrpowCoreFn>,
    pub report_msg: Option<LameReportFunction>,
    pub report_dbg: Option<LameReportFunction>,
    pub report_err: Option<LameReportFunction>,
}

/// Port of `put_be16()` (util.h): store `value` big-endian in the
/// first 2 bytes. Panics if `bytes` is shorter than 2, where C
/// would write out of bounds.
pub fn put_be16(bytes: &mut [u8], value: u16) {
    bytes[0] = (value >> 8) as u8;
    bytes[1] = value as u8;
}

/// Port of `put_be32()` (util.h): store `value` big-endian in the
/// first 4 bytes. Panics if `bytes` is shorter than 4, where C
/// would write out of bounds.
pub fn put_be32(bytes: &mut [u8], value: u32) {
    bytes[0] = (value >> 24) as u8;
    bytes[1] = (value >> 16) as u8;
    bytes[2] = (value >> 8) as u8;
    bytes[3] = value as u8;
}
