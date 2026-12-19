//! Port of `libmp3lame/gain_analysis.c` (with `gain_analysis.h`):
//! ReplayGain analysis. Incoming samples run through a Yule
//! (equal-loudness) IIR filter and a Butterworth high-pass; the
//! RMS level of each 50 ms window is histogrammed, and
//! [`get_title_gain`] reports the recommended dB change from the
//! 95th-percentile window.
//!
//! Skipped SIMD variants (scalar path only, per PORTING.md): the
//! FLAME-added ARM NEON 4-step block-recurrence forms of
//! `filterYule`/`filterYule2`/`filterButterSum`/`filterButter2Sum`
//! (gain_analysis.c, `GA_NEON`). Those use fused multiply-add and
//! a reassociated recurrence, so they round differently from the
//! scalar form; the scalar form is what the x86-64 reference build
//! runs and what the golden corpus is captured against.
//!
//! Buffer layout follows the C struct (see [`ReplaygainData`]):
//! the C `linpre`/`lstep`/`lout` pointers (and right-channel
//! twins) are offsets into the `*buf` arrays, set to [`MAX_ORDER`]
//! by [`init_gain_analysis`] so the first [`MAX_ORDER`] entries of
//! each buffer hold filter history. The filter helpers below take
//! slices that include that history: `input[0..order]` is the
//! history the C code reads as `input[-order..0]`, and outputs are
//! written from `output[order]` on.
//!
//! ReplayGainAnalysis: Copyright (C) 2001 David Robinson and Glen
//! Sawyer; improvements by Frank Klemm and Marcel Muller. FLAME
//! modifications 2026-12-16 (NEON paths, skipped here).
//! LGPL-2.0-or-later, same as LAME/FLAME.

use crate::types::{
    multiple_of, FloatT, ReplaygainData, STEPS_per_dB, BUTTER_ORDER, GAIN_ANALYSIS_ERROR,
    GAIN_ANALYSIS_OK, GAIN_NOT_ENOUGH_SAMPLES, INIT_GAIN_ANALYSIS_ERROR, INIT_GAIN_ANALYSIS_OK,
    MAX_ORDER, PINK_REF, RMS_PERCENTILE, RMS_WINDOW_TIME_DENOMINATOR, RMS_WINDOW_TIME_NUMERATOR,
    YULE_ORDER,
};

/// Port of `ABYule` (gain_analysis.c): Yule filter coefficients,
/// one row per sample frequency ([0] 48 kHz, [1] 44.1 kHz,
/// [2] 32 kHz, [3] 24 kHz, [4] 22050 Hz, [5] 16 kHz, [6] 12 kHz,
/// [7] 11025 Hz, [8] 8 kHz). The C rows are
/// `multiple_of(4, 2 * YULE_ORDER + 1)` wide with the last three
/// entries zero-padded by the initializer; kept explicit here.
/// Values copied digit for digit from C, hence the precision
/// allowance (same as `costab` in types.rs).
#[allow(non_upper_case_globals, clippy::excessive_precision)]
const ABYule: [[FloatT; multiple_of(4, 2 * YULE_ORDER + 1)]; 9] = [
    [
        0.00288463683916,
        0.00012025322027,
        0.00306428023191,
        0.00594298065125,
        -0.02074045215285,
        0.02161526843274,
        -0.01655260341619,
        -0.00009291677959,
        -0.00123395316851,
        -0.02160367184185,
        0.03857599435200,
        0.13919314567432,
        -0.86984376593551,
        2.75465861874613,
        -5.87257861775999,
        9.48293806319790,
        -12.28759895145294,
        13.05504219327545,
        -11.34170355132042,
        7.81501653005538,
        -3.84664617118067,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.00187763777362,
        0.00674613682247,
        -0.00240879051584,
        0.01624864962975,
        -0.02596338512915,
        0.02245293253339,
        -0.00834990904936,
        -0.00851165645469,
        -0.00848709379851,
        -0.02911007808948,
        0.05418656406430,
        0.13149317958808,
        -0.75104302451432,
        2.19611684890774,
        -4.39470996079559,
        6.85401540936998,
        -8.81498681370155,
        9.47693607801280,
        -8.54751527471874,
        6.36317777566148,
        -3.47845948550071,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.00881362733839,
        0.00651420667831,
        -0.01390589421898,
        0.03174092540049,
        0.00222312597743,
        0.04781476674921,
        -0.05588393329856,
        0.02163541888798,
        -0.06247880153653,
        -0.09331049056315,
        0.15457299681924,
        0.02347897407020,
        -0.05032077717131,
        0.16378164858596,
        -0.45953458054983,
        1.00595954808547,
        -1.67148153367602,
        2.23697657451713,
        -2.64577170229825,
        2.84868151156327,
        -2.37898834973084,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.02950134983287,
        0.00205861885564,
        -0.00000828086748,
        0.06276101321749,
        -0.00584456039913,
        -0.02364141202522,
        -0.00915702933434,
        0.03282930172664,
        -0.08587323730772,
        -0.22613988682123,
        0.30296907319327,
        0.00302439095741,
        0.02005851806501,
        0.04500235387352,
        -0.22138138954925,
        0.39120800788284,
        -0.22638893773906,
        -0.16276719120440,
        -0.25656257754070,
        1.07977492259970,
        -1.61273165137247,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.01760176568150,
        -0.01635381384540,
        0.00832043980773,
        0.05724228140351,
        -0.00589500224440,
        -0.00469977914380,
        -0.07834489609479,
        0.11921148675203,
        -0.11828570177555,
        -0.25572241425570,
        0.33642304856132,
        0.02977207319925,
        -0.04237348025746,
        0.08333755284107,
        -0.04067510197014,
        -0.12453458140019,
        0.47854794562326,
        -0.80774944671438,
        0.12205022308084,
        0.87350271418188,
        -1.49858979367799,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.00541907748707,
        -0.03193428438915,
        -0.01863887810927,
        0.10478503600251,
        0.04097565135648,
        -0.12398163381748,
        0.04078262797139,
        -0.01419140100551,
        -0.22784394429749,
        -0.14351757464547,
        0.44915256608450,
        0.03222754072173,
        0.05784820375801,
        0.06747620744683,
        0.00613424350682,
        0.22199650564824,
        -0.42029820170918,
        0.00213767857124,
        -0.37256372942400,
        0.29661783706366,
        -0.62820619233671,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.00588215443421,
        -0.03788984554840,
        0.08647503780351,
        0.00647310677246,
        -0.27562961986224,
        0.30931782841830,
        -0.18901604199609,
        0.16744243493672,
        0.16242137742230,
        -0.75464456939302,
        0.56619470757641,
        0.01807364323573,
        0.01639907836189,
        -0.04784254229033,
        0.06739368333110,
        -0.33032403314006,
        0.45054734505008,
        0.00819999645858,
        -0.26806001042947,
        0.29156311971249,
        -1.04800335126349,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.00749618797172,
        -0.03721611395801,
        0.06920467763959,
        0.01628462406333,
        -0.25344790059353,
        0.15558449135573,
        0.02377945217615,
        0.17520704835522,
        -0.14289799034253,
        -0.53174909058578,
        0.58100494960553,
        0.01818801111503,
        0.02442357316099,
        -0.02505961724053,
        -0.05246019024463,
        -0.23313271880868,
        0.38952639978999,
        0.14728154134330,
        -0.20256413484477,
        -0.31863563325245,
        -0.51035327095184,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.02217936801134,
        0.04788665548180,
        -0.04060034127000,
        -0.11202315195388,
        -0.02459864859345,
        0.14590772289388,
        -0.10214864179676,
        0.04267842219415,
        -0.00275953611929,
        -0.42163034350696,
        0.53648789255105,
        0.04704409688120,
        0.05477720428674,
        -0.18823009262115,
        -0.17556493366449,
        0.15113130533216,
        0.26408300200955,
        -0.04678328784242,
        -0.03424681017675,
        -0.43193942311114,
        -0.25049871956020,
        0.0,
        0.0,
        0.0,
    ],
];

/// Port of `ABButter` (gain_analysis.c): Butterworth filter
/// coefficients, rows in the same sample-frequency order as
/// [`ABYule`]. The C rows are `multiple_of(4, 2 * BUTTER_ORDER +
/// 1)` wide with the last three entries zero-padded.
#[allow(non_upper_case_globals, clippy::excessive_precision)]
const ABButter: [[FloatT; multiple_of(4, 2 * BUTTER_ORDER + 1)]; 9] = [
    [
        0.98621192462708,
        0.97261396931306,
        -1.97242384925416,
        -1.97223372919527,
        0.98621192462708,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.98500175787242,
        0.97022847566350,
        -1.97000351574484,
        -1.96977855582618,
        0.98500175787242,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.97938932735214,
        0.95920349965459,
        -1.95877865470428,
        -1.95835380975398,
        0.97938932735214,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.97531843204928,
        0.95124613669835,
        -1.95063686409857,
        -1.95002759149878,
        0.97531843204928,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.97316523498161,
        0.94705070426118,
        -1.94633046996323,
        -1.94561023566527,
        0.97316523498161,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.96454515552826,
        0.93034775234268,
        -1.92909031105652,
        -1.92783286977036,
        0.96454515552826,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.96009142950541,
        0.92177618768381,
        -1.92018285901082,
        -1.91858953033784,
        0.96009142950541,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.95856916599601,
        0.91885558323625,
        -1.91713833199203,
        -1.91542108074780,
        0.95856916599601,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.94597685600279,
        0.89487434461664,
        -1.89195371200558,
        -1.88903307939452,
        0.94597685600279,
        0.0,
        0.0,
        0.0,
    ],
];

/// Port of the `YULE_SAMPLE` macro (gain_analysis.c): one output
/// sample of the Yule filter. `input[0..=YULE_ORDER]` is the C
/// `input[-10..=0]` window, `output[0..YULE_ORDER]` is
/// `output[-10..0]`. The grouping of the sums is the macro's,
/// preserved exactly.
fn yule_sample(input: &[FloatT], output: &[FloatT], kernel: &[FloatT]) -> FloatT {
    let y0 = input[0] * kernel[0];
    let y2 = input[1] * kernel[1];
    let y4 = input[2] * kernel[2];
    let y6 = input[3] * kernel[3];
    let s00 = y0 + y2 + y4 + y6;
    let y8 = input[4] * kernel[4];
    let y_a = input[5] * kernel[5];
    let y_c = input[6] * kernel[6];
    let y_e = input[7] * kernel[7];
    let s01 = y8 + y_a + y_c + y_e;
    let y_g = input[8] * kernel[8] + input[9] * kernel[9];
    let y_k = input[10] * kernel[10];

    let s1 = s00 + s01 + y_g + y_k;

    let x1 = output[0] * kernel[11] + output[1] * kernel[12];
    let x5 = output[2] * kernel[13] + output[3] * kernel[14];
    let x9 = output[4] * kernel[15] + output[5] * kernel[16];
    let x_d = output[6] * kernel[17] + output[7] * kernel[18];
    let x_h = output[8] * kernel[19] + output[9] * kernel[20];

    let s2 = x1 + x5 + x9 + x_d + x_h;

    s1 - s2
}

/// Port of `filterYule()` (gain_analysis.c), scalar path: run the
/// Yule filter over `n_samples` samples. `input` and `output`
/// include [`YULE_ORDER`] history entries before the first sample
/// (the C `input[-order]`/`output[-order]` contract); outputs are
/// written to `output[YULE_ORDER..YULE_ORDER + n_samples]`.
fn filter_yule(input: &[FloatT], output: &mut [FloatT], n_samples: usize, kernel: &[FloatT]) {
    for i in 0..n_samples {
        let v = yule_sample(&input[i..], &output[i..], kernel);
        output[YULE_ORDER + i] = v;
    }
}

/// Port of `filterButterSum()` (gain_analysis.c), scalar path: run
/// the Butterworth filter over `n_samples` samples and return the
/// sum of squared outputs. `input` and `output` include
/// [`BUTTER_ORDER`] history entries before the first sample. The
/// C return type is `Float_t`, so the `double` sum is rounded to
/// `f32` on return (and the mono caller widens it back).
fn filter_butter_sum(
    input: &[FloatT],
    output: &mut [FloatT],
    n_samples: usize,
    kernel: &[FloatT],
) -> FloatT {
    let (k0, k1, k2, k3, k4) = (kernel[0], kernel[1], kernel[2], kernel[3], kernel[4]);
    let mut sum = 0.0f64;
    let (mut xm2, mut xm1) = (input[0], input[1]);
    let (mut ym2, mut ym1) = (output[0], output[1]);
    for i in 0..n_samples {
        let x0 = input[BUTTER_ORDER + i];
        let y0 = (xm2 * k0 + xm1 * k2 + x0 * k4) - (ym2 * k1 + ym1 * k3);
        output[BUTTER_ORDER + i] = y0;
        sum += (y0 * y0) as f64;
        xm2 = xm1;
        xm1 = x0;
        ym2 = ym1;
        ym1 = y0;
    }
    sum as FloatT
}

/// Port of `filterYule2()` (gain_analysis.c), scalar path: run the
/// Yule filter over both channels of stereo input in one loop.
/// Slice layout as in [`filter_yule`].
fn filter_yule2(
    inl: &[FloatT],
    inr: &[FloatT],
    outl: &mut [FloatT],
    outr: &mut [FloatT],
    n_samples: usize,
    kernel: &[FloatT],
) {
    for i in 0..n_samples {
        let l = yule_sample(&inl[i..], &outl[i..], kernel);
        let r = yule_sample(&inr[i..], &outr[i..], kernel);
        outl[YULE_ORDER + i] = l;
        outr[YULE_ORDER + i] = r;
    }
}

/// Port of `filterButter2Sum()` (gain_analysis.c), scalar path:
/// run the Butterworth filter over both channels and accumulate
/// the L/R squared sums. Unlike [`filter_butter_sum`] the sums
/// stay `double` (the C out-parameters are `double *`). Slice
/// layout as in [`filter_butter_sum`].
#[allow(clippy::too_many_arguments)]
fn filter_butter2_sum(
    inl: &[FloatT],
    inr: &[FloatT],
    outl: &mut [FloatT],
    outr: &mut [FloatT],
    n_samples: usize,
    kernel: &[FloatT],
    sum_l_out: &mut f64,
    sum_r_out: &mut f64,
) {
    let (k0, k1, k2, k3, k4) = (kernel[0], kernel[1], kernel[2], kernel[3], kernel[4]);
    let (mut sl, mut sr) = (0.0f64, 0.0f64);
    let (mut xml2, mut xml1) = (inl[0], inl[1]);
    let (mut yml2, mut yml1) = (outl[0], outl[1]);
    let (mut xmr2, mut xmr1) = (inr[0], inr[1]);
    let (mut ymr2, mut ymr1) = (outr[0], outr[1]);
    for i in 0..n_samples {
        let xl = inl[BUTTER_ORDER + i];
        let xr = inr[BUTTER_ORDER + i];
        let yl = (xml2 * k0 + xml1 * k2 + xl * k4) - (yml2 * k1 + yml1 * k3);
        let yr = (xmr2 * k0 + xmr1 * k2 + xr * k4) - (ymr2 * k1 + ymr1 * k3);
        outl[BUTTER_ORDER + i] = yl;
        outr[BUTTER_ORDER + i] = yr;
        sl += (yl * yl) as f64;
        sr += (yr * yr) as f64;
        xml2 = xml1;
        xml1 = xl;
        yml2 = yml1;
        yml1 = yl;
        xmr2 = xmr1;
        xmr1 = xr;
        ymr2 = ymr1;
        ymr1 = yr;
    }
    *sum_l_out = sl;
    *sum_r_out = sr;
}

/// Port of `ResetSampleFrequency()` (gain_analysis.c, internal
/// linkage): zero the filter history, select the coefficient row
/// for `samplefreq`, and reset the RMS window state. Returns
/// [`INIT_GAIN_ANALYSIS_OK`] or [`INIT_GAIN_ANALYSIS_ERROR`] for an
/// unsupported sample frequency.
fn reset_sample_frequency(rg_data: &mut ReplaygainData, samplefreq: i64) -> i32 {
    // Zero out initial values, only first MAX_ORDER values.
    rg_data.linprebuf[..MAX_ORDER].fill(0.0);
    rg_data.rinprebuf[..MAX_ORDER].fill(0.0);
    rg_data.lstepbuf[..MAX_ORDER].fill(0.0);
    rg_data.rstepbuf[..MAX_ORDER].fill(0.0);
    rg_data.loutbuf[..MAX_ORDER].fill(0.0);
    rg_data.routbuf[..MAX_ORDER].fill(0.0);

    // The C switch is on `(int) samplefreq`.
    rg_data.freqindex = match samplefreq as i32 {
        48000 => 0,
        44100 => 1,
        32000 => 2,
        24000 => 3,
        22050 => 4,
        16000 => 5,
        12000 => 6,
        11025 => 7,
        8000 => 8,
        _ => return INIT_GAIN_ANALYSIS_ERROR,
    };

    rg_data.sampleWindow = (samplefreq * RMS_WINDOW_TIME_NUMERATOR + RMS_WINDOW_TIME_DENOMINATOR
        - 1)
        / RMS_WINDOW_TIME_DENOMINATOR;

    rg_data.lsum = 0.0;
    rg_data.rsum = 0.0;
    rg_data.totsamp = 0;

    rg_data.A.fill(0);

    INIT_GAIN_ANALYSIS_OK
}

/// Port of `InitGainAnalysis()` (gain_analysis.c): initialize
/// `rg_data` for `samplefreq` (one of 48000, 44100, 32000, 24000,
/// 22050, 16000, 12000, 11025, 8000). Returns
/// [`INIT_GAIN_ANALYSIS_OK`] if successful,
/// [`INIT_GAIN_ANALYSIS_ERROR`] if not. Must be called before
/// [`analyze_samples`]; the C pointer fields become offsets of
/// [`MAX_ORDER`] into their buffers.
pub fn init_gain_analysis(rg_data: &mut ReplaygainData, samplefreq: i64) -> i32 {
    if reset_sample_frequency(rg_data, samplefreq) != INIT_GAIN_ANALYSIS_OK {
        return INIT_GAIN_ANALYSIS_ERROR;
    }

    rg_data.linpre = MAX_ORDER;
    rg_data.rinpre = MAX_ORDER;
    rg_data.lstep = MAX_ORDER;
    rg_data.rstep = MAX_ORDER;
    rg_data.lout = MAX_ORDER;
    rg_data.rout = MAX_ORDER;

    INIT_GAIN_ANALYSIS_OK
}

/// Port of `AnalyzeSamples()` (gain_analysis.c): feed
/// `num_samples` samples to the analysis. For mono
/// (`num_channels == 1`) pass the buffer as `left_samples` and
/// `None` for `right_samples` (the C NULL); the right channel is
/// then fed the left samples, as in C. Returns
/// [`GAIN_ANALYSIS_OK`] if successful, [`GAIN_ANALYSIS_ERROR`] if
/// not.
///
/// Deviations forced by memory safety (C reads out of bounds or
/// loops forever instead): `num_samples` larger than a provided
/// slice, stereo without a right slice, and calling before
/// [`init_gain_analysis`] (non-positive `sampleWindow` or buffer
/// offsets below [`MAX_ORDER`]) return [`GAIN_ANALYSIS_ERROR`].
pub fn analyze_samples(
    rg_data: &mut ReplaygainData,
    left_samples: &[FloatT],
    right_samples: Option<&[FloatT]>,
    num_samples: usize,
    num_channels: i32,
) -> i32 {
    if num_samples == 0 {
        return GAIN_ANALYSIS_OK;
    }

    let right_samples: &[FloatT] = match num_channels {
        1 => left_samples,
        2 => match right_samples {
            Some(r) => r,
            None => return GAIN_ANALYSIS_ERROR,
        },
        _ => return GAIN_ANALYSIS_ERROR,
    };
    if num_samples > left_samples.len() || num_samples > right_samples.len() {
        return GAIN_ANALYSIS_ERROR;
    }
    if rg_data.sampleWindow <= 0
        || rg_data.linpre < MAX_ORDER
        || rg_data.rinpre < MAX_ORDER
        || rg_data.lstep < MAX_ORDER
        || rg_data.rstep < MAX_ORDER
        || rg_data.lout < MAX_ORDER
        || rg_data.rout < MAX_ORDER
        || !(0..ABYule.len() as i32).contains(&rg_data.freqindex)
    {
        return GAIN_ANALYSIS_ERROR;
    }
    let freqindex = rg_data.freqindex as usize;

    let mut batch_samples = num_samples as i64;
    let mut cur_sample_pos: i64 = 0;

    // Stage the first MAX_ORDER samples behind the input history;
    // the loop reads them from linprebuf/rinprebuf until the
    // position reaches MAX_ORDER, then reads the caller's slices
    // directly (their own previous samples are the history).
    let head = if num_samples < MAX_ORDER {
        num_samples
    } else {
        MAX_ORDER
    };
    rg_data.linprebuf[MAX_ORDER..MAX_ORDER + head].copy_from_slice(&left_samples[..head]);
    rg_data.rinprebuf[MAX_ORDER..MAX_ORDER + head].copy_from_slice(&right_samples[..head]);

    while batch_samples > 0 {
        let mut cur_samples = if batch_samples > rg_data.sampleWindow - rg_data.totsamp {
            rg_data.sampleWindow - rg_data.totsamp
        } else {
            batch_samples
        };
        if cur_sample_pos < MAX_ORDER as i64 && cur_samples > MAX_ORDER as i64 - cur_sample_pos {
            cur_samples = MAX_ORDER as i64 - cur_sample_pos;
        }
        if cur_samples <= 0 {
            // C would spin here on a totsamp > sampleWindow state;
            // the check at the loop tail reports it as an error.
            return GAIN_ANALYSIS_ERROR;
        }
        let n = cur_samples as usize;
        let pos = cur_sample_pos as usize;
        let tot = rg_data.totsamp as usize;

        let (sum_l, sum_r) = if num_channels == 2 {
            let (cur_left, cur_right): (&[FloatT], &[FloatT]) = if pos < MAX_ORDER {
                (
                    &rg_data.linprebuf[pos..pos + MAX_ORDER + n],
                    &rg_data.rinprebuf[pos..pos + MAX_ORDER + n],
                )
            } else {
                (
                    &left_samples[pos - MAX_ORDER..pos + n],
                    &right_samples[pos - MAX_ORDER..pos + n],
                )
            };
            filter_yule2(
                cur_left,
                cur_right,
                &mut rg_data.lstepbuf[rg_data.lstep + tot - MAX_ORDER..rg_data.lstep + tot + n],
                &mut rg_data.rstepbuf[rg_data.rstep + tot - MAX_ORDER..rg_data.rstep + tot + n],
                n,
                &ABYule[freqindex],
            );
            let (mut sum_l, mut sum_r) = (0.0f64, 0.0f64);
            filter_butter2_sum(
                &rg_data.lstepbuf[rg_data.lstep + tot - BUTTER_ORDER..rg_data.lstep + tot + n],
                &rg_data.rstepbuf[rg_data.rstep + tot - BUTTER_ORDER..rg_data.rstep + tot + n],
                &mut rg_data.loutbuf[rg_data.lout + tot - BUTTER_ORDER..rg_data.lout + tot + n],
                &mut rg_data.routbuf[rg_data.rout + tot - BUTTER_ORDER..rg_data.rout + tot + n],
                n,
                &ABButter[freqindex],
                &mut sum_l,
                &mut sum_r,
            );
            (sum_l, sum_r)
        } else {
            // Mono is filtered once. Both sums then take the left
            // result (widened back from filter_butter_sum's f32
            // return, as in C).
            let cur_left: &[FloatT] = if pos < MAX_ORDER {
                &rg_data.linprebuf[pos..pos + MAX_ORDER + n]
            } else {
                &left_samples[pos - MAX_ORDER..pos + n]
            };
            filter_yule(
                cur_left,
                &mut rg_data.lstepbuf[rg_data.lstep + tot - MAX_ORDER..rg_data.lstep + tot + n],
                n,
                &ABYule[freqindex],
            );
            let sum_l = filter_butter_sum(
                &rg_data.lstepbuf[rg_data.lstep + tot - BUTTER_ORDER..rg_data.lstep + tot + n],
                &mut rg_data.loutbuf[rg_data.lout + tot - BUTTER_ORDER..rg_data.lout + tot + n],
                n,
                &ABButter[freqindex],
            ) as f64;
            (sum_l, sum_l)
        };
        rg_data.lsum += sum_l;
        rg_data.rsum += sum_r;

        batch_samples -= cur_samples;
        cur_sample_pos += cur_samples;
        rg_data.totsamp += cur_samples;
        if rg_data.totsamp == rg_data.sampleWindow {
            // Get the Root Mean Square (RMS) for this set of samples.
            let val = STEPS_per_dB as f64
                * 10.0
                * ((rg_data.lsum + rg_data.rsum) / rg_data.totsamp as f64 * 0.5 + 1e-37).log10();
            let mut ival = if val <= 0.0 { 0 } else { val as usize };
            if ival >= rg_data.A.len() {
                ival = rg_data.A.len() - 1;
            }
            rg_data.A[ival] = rg_data.A[ival].wrapping_add(1);
            rg_data.lsum = 0.0;
            rg_data.rsum = 0.0;
            // Move the last MAX_ORDER filtered samples to the front
            // of each buffer, where they become the next window's
            // filter history (C memmove from buf + totsamp).
            let tot = rg_data.totsamp as usize;
            rg_data.loutbuf.copy_within(tot..tot + MAX_ORDER, 0);
            rg_data.routbuf.copy_within(tot..tot + MAX_ORDER, 0);
            rg_data.lstepbuf.copy_within(tot..tot + MAX_ORDER, 0);
            rg_data.rstepbuf.copy_within(tot..tot + MAX_ORDER, 0);
            rg_data.totsamp = 0;
        }
        if rg_data.totsamp > rg_data.sampleWindow {
            // Somehow I really screwed up: error in programming!
            // (C comment, kept.)
            return GAIN_ANALYSIS_ERROR;
        }
    }

    // Keep the last MAX_ORDER input samples as the next call's
    // filter history.
    if num_samples < MAX_ORDER {
        rg_data.linprebuf.copy_within(num_samples..MAX_ORDER, 0);
        rg_data.rinprebuf.copy_within(num_samples..MAX_ORDER, 0);
        rg_data.linprebuf[MAX_ORDER - num_samples..MAX_ORDER]
            .copy_from_slice(&left_samples[..num_samples]);
        rg_data.rinprebuf[MAX_ORDER - num_samples..MAX_ORDER]
            .copy_from_slice(&right_samples[..num_samples]);
    } else {
        rg_data.linprebuf[..MAX_ORDER]
            .copy_from_slice(&left_samples[num_samples - MAX_ORDER..num_samples]);
        rg_data.rinprebuf[..MAX_ORDER]
            .copy_from_slice(&right_samples[num_samples - MAX_ORDER..num_samples]);
    }

    GAIN_ANALYSIS_OK
}

/// Port of `analyzeResult()` (gain_analysis.c): recommended dB
/// change from the RMS histogram `array`, or
/// [`GAIN_NOT_ENOUGH_SAMPLES`] when no window was recorded. The C
/// `len` parameter is the slice length here.
fn analyze_result(array: &[u32]) -> FloatT {
    let mut elems: u32 = 0;
    for &count in array {
        elems = elems.wrapping_add(count);
    }
    if elems == 0 {
        return GAIN_NOT_ENOUGH_SAMPLES as FloatT;
    }

    let upper = (elems as f64 * (1.0 - RMS_PERCENTILE)).ceil() as u32;
    let mut sum: u32 = 0;
    let mut i = 0usize;
    for (idx, &count) in array.iter().enumerate().rev() {
        sum = sum.wrapping_add(count);
        if sum >= upper {
            i = idx;
            break;
        }
    }

    PINK_REF as FloatT - i as FloatT / STEPS_per_dB as FloatT
}

/// Port of `GetTitleGain()` (gain_analysis.c): recommended dB
/// level change for all samples analyzed since the last
/// [`get_title_gain`] or [`init_gain_analysis`] call, or
/// [`GAIN_NOT_ENOUGH_SAMPLES`] if no full RMS window was seen.
/// Resets the histogram and filter history, as in C.
pub fn get_title_gain(rg_data: &mut ReplaygainData) -> FloatT {
    let retval = analyze_result(&rg_data.A);

    rg_data.A.fill(0);
    for i in 0..MAX_ORDER {
        rg_data.linprebuf[i] = 0.0;
        rg_data.lstepbuf[i] = 0.0;
        rg_data.loutbuf[i] = 0.0;
        rg_data.rinprebuf[i] = 0.0;
        rg_data.rstepbuf[i] = 0.0;
        rg_data.routbuf[i] = 0.0;
    }

    rg_data.totsamp = 0;
    rg_data.lsum = 0.0;
    rg_data.rsum = 0.0;
    retval
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random samples at 16-bit scale, the
    /// scale LAME feeds the analysis.
    fn noise(n: usize) -> Vec<FloatT> {
        let mut state: u32 = 0x1234_5678;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 9) as f32 / (1u32 << 23) as f32 - 1.0) * 10_000.0
            })
            .collect()
    }

    fn sine(n: usize, freq: f64, amp: f64) -> Vec<FloatT> {
        (0..n)
            .map(|i| (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / 44100.0).sin()) as f32)
            .collect()
    }

    #[test]
    fn yule_impulse_response_spot_check() {
        // Zero history, unit impulse as the first sample: only the
        // kernel[10] term survives. Second sample: impulse is now
        // input[-1] and the first output is output[-1].
        let mut input = vec![0.0f32; YULE_ORDER + 3];
        input[YULE_ORDER] = 1.0;
        let mut output = vec![0.0f32; YULE_ORDER + 3];
        let kernel = &ABYule[1];
        filter_yule(&input, &mut output, 3, kernel);
        assert_eq!(output[YULE_ORDER], kernel[10]);
        assert_eq!(output[YULE_ORDER + 1], kernel[9] - kernel[10] * kernel[20]);
        assert!(output[YULE_ORDER + 2].is_finite());
    }

    #[test]
    fn butter_impulse_response_spot_check() {
        let mut input = vec![0.0f32; BUTTER_ORDER + 4];
        input[BUTTER_ORDER] = 1.0;
        let mut output = vec![0.0f32; BUTTER_ORDER + 4];
        let kernel = &ABButter[1];
        let sum = filter_butter_sum(&input, &mut output, 4, kernel);
        assert_eq!(output[BUTTER_ORDER], kernel[4]);
        assert_eq!(output[BUTTER_ORDER + 1], kernel[2] - kernel[4] * kernel[3]);
        assert!(sum > 0.0);
    }

    #[test]
    fn butter_dc_is_rejected() {
        // The Butterworth stage is a high-pass: a constant input
        // must decay to (near) zero output.
        let input = vec![1000.0f32; BUTTER_ORDER + 44100];
        let mut output = vec![0.0f32; BUTTER_ORDER + 44100];
        filter_butter_sum(&input, &mut output, 44100, &ABButter[1]);
        let tail = output[BUTTER_ORDER + 44099];
        assert!(tail.abs() < 0.01, "DC tail {tail}");
    }

    #[test]
    fn analyze_result_empty() {
        let array = vec![0u32; STEPS_per_dB * 120];
        assert_eq!(analyze_result(&array), GAIN_NOT_ENOUGH_SAMPLES as FloatT);
    }

    #[test]
    fn analyze_result_single_bin() {
        let mut array = vec![0u32; STEPS_per_dB * 120];
        array[6500] = 100;
        // 95th-percentile window at 65.00 dB steps: 64.82 - 65.
        let gain = analyze_result(&array);
        assert!(
            (gain - (PINK_REF as f32 - 65.0)).abs() < 1e-6,
            "gain {gain}"
        );
    }

    #[test]
    fn analyze_result_percentile_boundary() {
        // upper = ceil(100 * (1 - 0.95)); in f64, 1 - 0.95 is
        // slightly above 0.05, so upper is 6, not 5 (same in C).
        let mut array = vec![0u32; STEPS_per_dB * 120];
        array[6000] = 94;
        array[7000] = 6;
        assert!((analyze_result(&array) - (PINK_REF as f32 - 70.0)).abs() < 1e-6);
        // One window fewer at the top pushes the percentile down.
        array[6000] = 95;
        array[7000] = 5;
        assert!((analyze_result(&array) - (PINK_REF as f32 - 60.0)).abs() < 1e-6);
    }

    #[test]
    fn init_rejects_unknown_sample_frequency() {
        let mut rg = ReplaygainData::default();
        assert_eq!(init_gain_analysis(&mut rg, 12345), INIT_GAIN_ANALYSIS_ERROR);
        assert_eq!(init_gain_analysis(&mut rg, 44100), INIT_GAIN_ANALYSIS_OK);
        assert_eq!(rg.sampleWindow, 2205);
        assert_eq!(rg.freqindex, 1);
    }

    #[test]
    fn title_gain_without_samples() {
        let mut rg = ReplaygainData::default();
        assert_eq!(init_gain_analysis(&mut rg, 44100), INIT_GAIN_ANALYSIS_OK);
        assert_eq!(get_title_gain(&mut rg), GAIN_NOT_ENOUGH_SAMPLES as FloatT);
    }

    #[test]
    fn silence_gain_is_pink_ref() {
        let mut rg = ReplaygainData::default();
        assert_eq!(init_gain_analysis(&mut rg, 44100), INIT_GAIN_ANALYSIS_OK);
        let silence = vec![0.0f32; 44100];
        assert_eq!(
            analyze_samples(&mut rg, &silence, None, silence.len(), 1),
            GAIN_ANALYSIS_OK
        );
        // Every window lands in bin 0, so gain = PINK_REF - 0.
        assert_eq!(get_title_gain(&mut rg), PINK_REF as FloatT);
    }

    #[test]
    fn loud_sine_gets_negative_gain() {
        let mut rg = ReplaygainData::default();
        assert_eq!(init_gain_analysis(&mut rg, 44100), INIT_GAIN_ANALYSIS_OK);
        let tone = sine(88200, 1000.0, 10_000.0);
        assert_eq!(
            analyze_samples(&mut rg, &tone, None, tone.len(), 1),
            GAIN_ANALYSIS_OK
        );
        let gain = get_title_gain(&mut rg);
        // A 1 kHz sine at -10 dBFS peak is well above the 89 dB
        // reference, so the recommended change is negative.
        assert!(gain > -8.0 && gain < -1.0, "gain {gain}");
    }

    #[test]
    fn chunked_input_matches_whole_input() {
        // The history bookkeeping must make the histogram
        // independent of how the caller chunks the samples,
        // including chunks smaller than MAX_ORDER.
        let samples = noise(20_000);

        let mut whole = ReplaygainData::default();
        assert_eq!(init_gain_analysis(&mut whole, 44100), INIT_GAIN_ANALYSIS_OK);
        assert_eq!(
            analyze_samples(&mut whole, &samples, None, samples.len(), 1),
            GAIN_ANALYSIS_OK
        );

        let mut chunked = ReplaygainData::default();
        assert_eq!(
            init_gain_analysis(&mut chunked, 44100),
            INIT_GAIN_ANALYSIS_OK
        );
        for chunk in samples.chunks(7) {
            assert_eq!(
                analyze_samples(&mut chunked, chunk, None, chunk.len(), 1),
                GAIN_ANALYSIS_OK
            );
        }
        assert_eq!(whole.A, chunked.A);
        assert_eq!(get_title_gain(&mut whole), get_title_gain(&mut chunked));
    }

    #[test]
    fn stereo_identical_channels_matches_mono() {
        // Mono sums pass through filter_butter_sum's f32 return,
        // stereo sums stay f64, so allow a couple of histogram
        // steps (0.01 dB each) of difference.
        let samples = noise(44_100);

        let mut mono = ReplaygainData::default();
        assert_eq!(init_gain_analysis(&mut mono, 44100), INIT_GAIN_ANALYSIS_OK);
        assert_eq!(
            analyze_samples(&mut mono, &samples, None, samples.len(), 1),
            GAIN_ANALYSIS_OK
        );

        let mut stereo = ReplaygainData::default();
        assert_eq!(
            init_gain_analysis(&mut stereo, 44100),
            INIT_GAIN_ANALYSIS_OK
        );
        assert_eq!(
            analyze_samples(&mut stereo, &samples, Some(&samples), samples.len(), 2),
            GAIN_ANALYSIS_OK
        );

        let diff = (get_title_gain(&mut mono) - get_title_gain(&mut stereo)).abs();
        assert!(diff <= 0.02, "mono/stereo gain diff {diff}");
    }

    #[test]
    fn analyze_rejects_bad_channel_count() {
        let mut rg = ReplaygainData::default();
        assert_eq!(init_gain_analysis(&mut rg, 44100), INIT_GAIN_ANALYSIS_OK);
        let samples = noise(100);
        assert_eq!(
            analyze_samples(&mut rg, &samples, None, samples.len(), 3),
            GAIN_ANALYSIS_ERROR
        );
        // C checks num_samples == 0 before the channel count.
        assert_eq!(
            analyze_samples(&mut rg, &samples, None, 0, 3),
            GAIN_ANALYSIS_OK
        );
    }
}
