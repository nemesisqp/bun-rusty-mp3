//! Port of `libmp3lame/lame.c` (FLAME fork of LAME 4.1 beta 1):
//! encoder lifecycle (`lame_init`, `lame_init_params`,
//! `lame_encode_buffer*`, `lame_encode_flush`, `lame_close`), the
//! FLAME CBR podcast preset (`apply_podcast_defaults`), config
//! reporting and the bitrate/block-type histograms.
//!
//! C pointers become slices/`Option`s: an empty PCM slice is the C
//! NULL buffer, `mp3buf_size == 0` still means "unchecked" but the
//! output slice always bounds writes, and `lame_close` takes the
//! owning [`LameT`] slot. ID3 writing and the decoder are excluded
//! (PORTING.md); their entry points are stubs at the end of this
//! file. `apply_preset`/`lame_set_*`/`lame_get_*` are referenced
//! through the `presets`/`set_get` modules, and the per-frame
//! encode through `encoder::lame_encode_mp3_frame`, by their C
//! names.

use std::io::{Read, Seek, SeekFrom, Write};

use crate::api::{
    BufferConstraint, HipT, LameErrorcodes, LameGlobalFlags, LameT, MpegMode, PresetMode, VbrMode,
    LAME_FLAME_LOOKAHEAD_FRAMES,
};
use crate::bitstream::{
    copy_buffer, flush_bitstream, get_max_frame_buffer_size_by_constraint, init_bit_stream_w,
};
use crate::flame_quant::flame_pending;
use crate::gain_analysis::{analyze_samples, get_title_gain, init_gain_analysis};
use crate::psymodel::psymodel_init;
use crate::quantize_pvt::{iteration_init, sfBandIndex};
use crate::tables::bitrate_table;
use crate::types::{
    double_is_finite, eq, float_is_finite, sample_t, LameInternalFlags, Max, Min,
    NoiseShapingAmpMode, SBMAX_l, SBMAX_s, SessionConfig, ShortBlock, VectorImpl, BLKSIZE,
    ENCDELAY, FFTOFFSET, FLOAT, GAIN_ANALYSIS_ERROR, GAIN_NOT_ENOUGH_SAMPLES, LAME_ID,
    MAX_FREE_FORMAT_KBPS, MAX_INPUT_SCALE, MAX_UPSAMPLING_RATIO, MAX_U_32_NUM, MDCTDELAY,
    MFBUF_SIZE, MFSIZE, PI, POSTDELAY, PSFB12, PSFB21, SAMPLES_PER_GRANULE, VECTOR_IMPL_AUTO,
    VECTOR_IMPL_NAME_MAX,
};
use crate::util::{
    fill_buffer, floorMP3Frequency, free_init_state, freegfc, has_AVX2, has_AVX512, has_NEON,
    has_SSE2, init_log_table, isResamplingNecessary, lame_errorf, lame_msgf, lame_report_def,
    map2MP3Frequency, nearestBitrateFullIndex, vector_impl_available_list, vector_impl_display,
    vector_impl_init, vector_impl_name, vector_implementation, BitrateIndex, FindNearestBitrate,
    SmpFrqIndex,
};
use crate::vbr_tag::{InitVbrTag, PutVbrTag};
use crate::version::{get_lame_os_bitness, get_lame_url, get_lame_version};

/// Port of `LAME_DEFAULT_QUALITY` (lame.c:74).
const LAME_DEFAULT_QUALITY: i32 = 3;

/// Port of `is_lame_global_flags_valid()` (lame.c:78): 1 if `gfp`
/// is a live encoder instance, 0 for C NULL or a stale `class_id`.
pub fn is_lame_global_flags_valid(gfp: Option<&LameGlobalFlags>) -> i32 {
    match gfp {
        None => 0,
        Some(gfp) => {
            if gfp.class_id != LAME_ID {
                0
            } else {
                1
            }
        }
    }
}

/// Port of `is_lame_internal_flags_valid()` (lame.c:96): 1 if the
/// internal state exists and `lame_init_params` completed, else 0.
pub fn is_lame_internal_flags_valid(gfc: &LameInternalFlags) -> i32 {
    if gfc.class_id != LAME_ID as u64 {
        return 0;
    }
    if gfc.lame_init_params_successful <= 0 {
        return 0;
    }
    1
}

/// Port of `filter_coef()` (lame.c:108): polyphase transition-band
/// coefficient, `cos(PI/2 * x)` clamped outside `[0, 1]`.
fn filter_coef(x: FLOAT) -> FLOAT {
    if x > 1.0 {
        return 0.0;
    }
    if x <= 0.0 {
        return 1.0;
    }
    (PI / 2.0 * x as f64).cos() as FLOAT
}

/// Port of `lame_init_params_ppflt()` (lame.c:120): snap the
/// lowpass/highpass transition bands to polyphase subbands and fill
/// `sv_enc.amp_filter`.
fn lame_init_params_ppflt(gfc: &mut LameInternalFlags) {
    let cfg = &mut gfc.cfg;

    /***************************************************************/
    /* compute info needed for polyphase filter (filter type==0, default) */
    /***************************************************************/

    let mut band: i32;
    let mut maxband: i32;
    let mut minband: i32;
    let mut freq: FLOAT;
    let mut lowpass_band: i32 = 32;
    let mut highpass_band: i32 = -1;

    if cfg.lowpass1 > 0.0 {
        minband = 999;
        band = 0;
        while band <= 31 {
            freq = (band as f64 / 31.0) as FLOAT;
            /* this band and above will be zeroed: */
            if freq >= cfg.lowpass2 {
                lowpass_band = Min(lowpass_band, band);
            }
            if cfg.lowpass1 < freq && freq < cfg.lowpass2 {
                minband = Min(minband, band);
            }
            band += 1;
        }

        /* compute the *actual* transition band implemented by
         * the polyphase filter */
        if minband == 999 {
            cfg.lowpass1 = ((lowpass_band as f64 - 0.75) / 31.0) as FLOAT;
        } else {
            cfg.lowpass1 = ((minband as f64 - 0.75) / 31.0) as FLOAT;
        }
        cfg.lowpass2 = (lowpass_band as f64 / 31.0) as FLOAT;
    }

    /* make sure highpass filter is within 90% of what the effective
     * highpass frequency will be */
    let mut highpass_disabled = false;
    if cfg.highpass2 > 0.0 && (cfg.highpass2 as f64) < 0.9 * (0.75 / 31.0) {
        cfg.highpass1 = 0.0;
        cfg.highpass2 = 0.0;
        highpass_disabled = true;
    }
    if highpass_disabled {
        lame_msgf(
            Some(gfc),
            "Warning: highpass filter disabled.  highpass frequency too small\n",
        );
    }
    let LameInternalFlags { cfg, sv_enc, .. } = gfc;

    if cfg.highpass2 > 0.0 {
        maxband = -1;
        band = 0;
        while band <= 31 {
            freq = (band as f64 / 31.0) as FLOAT;
            /* this band and below will be zereod */
            if freq <= cfg.highpass1 {
                highpass_band = Max(highpass_band, band);
            }
            if cfg.highpass1 < freq && freq < cfg.highpass2 {
                maxband = Max(maxband, band);
            }
            band += 1;
        }
        /* compute the *actual* transition band implemented by
         * the polyphase filter */
        cfg.highpass1 = (highpass_band as f64 / 31.0) as FLOAT;
        if maxband == -1 {
            cfg.highpass2 = ((highpass_band as f64 + 0.75) / 31.0) as FLOAT;
        } else {
            cfg.highpass2 = ((maxband as f64 + 0.75) / 31.0) as FLOAT;
        }
    }

    band = 0;
    while band < 32 {
        freq = band as FLOAT / 31.0f32;
        let fc1: FLOAT = if cfg.highpass2 > cfg.highpass1 {
            filter_coef((cfg.highpass2 - freq) / (cfg.highpass2 - cfg.highpass1 + 1e-20f32))
        } else {
            1.0f32
        };
        let fc2: FLOAT = if cfg.lowpass2 > cfg.lowpass1 {
            filter_coef((freq - cfg.lowpass1) / (cfg.lowpass2 - cfg.lowpass1 + 1e-20f32))
        } else {
            1.0f32
        };
        sv_enc.amp_filter[band as usize] = fc1 * fc2;
        band += 1;
    }
}

/// Port of `optimum_bandwidth()` (lame.c:200): the default lowpass
/// frequency for a total bitrate. `upperlimit` (highpass) is unused
/// in C and left untouched.
fn optimum_bandwidth(lowerlimit: &mut f64, _upperlimit: &mut f64, bitrate: i32) {
    /* the lowpass in Hz, one row for each entry of full_bitrate_table */
    let lowpass_by_bitrate: [i32; 17] = [
        2000,  /*   8 kbps */
        3700,  /*  16 */
        3900,  /*  24 */
        5500,  /*  32 */
        7000,  /*  40 */
        7500,  /*  48 */
        10000, /*  56 */
        11000, /*  64 */
        13500, /*  80 */
        15100, /*  96 */
        15600, /* 112 */
        17000, /* 128 */
        17500, /* 160 */
        18600, /* 192 */
        19400, /* 224 */
        19700, /* 256 */
        20500, /* 320 */
    ];

    let table_index = nearestBitrateFullIndex(bitrate);

    *lowerlimit = lowpass_by_bitrate[table_index as usize] as f64;
}

/// Port of `nspsytune_db()` (lame.c:268): one signed 6-bit field of
/// the packed exp_nspsytune value, in dB in quarter-dB steps.
fn nspsytune_db(nsp: i32, shift: i32) -> f32 {
    let mut field = (nsp >> shift) & 63;
    if field >= 32 {
        field -= 64;
    }
    field as f32 * 0.25f32
}

/// Port of `optimum_samplefreq()` (lame.c:278): output sample rate
/// that keeps sfb21 unused for the given lowpass.
fn optimum_samplefreq(lowpassfreq: i32, input_samplefreq: i32) -> i32 {
    let mut suggested_samplefreq = floorMP3Frequency(input_samplefreq);

    if suggested_samplefreq == 0 {
        suggested_samplefreq = 44100;
    }

    if lowpassfreq == -1 {
        return suggested_samplefreq;
    }

    if lowpassfreq <= 15960 {
        suggested_samplefreq = 44100;
    }
    if lowpassfreq <= 15250 {
        suggested_samplefreq = 32000;
    }
    if lowpassfreq <= 11220 {
        suggested_samplefreq = 24000;
    }
    if lowpassfreq <= 9970 {
        suggested_samplefreq = 22050;
    }
    if lowpassfreq <= 7230 {
        suggested_samplefreq = 16000;
    }
    if lowpassfreq <= 5420 {
        suggested_samplefreq = 12000;
    }
    if lowpassfreq <= 4510 {
        suggested_samplefreq = 11025;
    }
    if lowpassfreq <= 3970 {
        suggested_samplefreq = 8000;
    }

    if input_samplefreq < suggested_samplefreq {
        /* choose a valid MPEG sample frequency above the input sample frequency
          to avoid SFB21/12 bitrate bloat
          rh 061115
        */
        return map2MP3Frequency(input_samplefreq);
    }
    suggested_samplefreq
}

/// Port of `lame_init_qval()` (lame.c:323): internal algorithm
/// flags from the quality setting. The internal flags are passed
/// separately because the caller holds them outside `gfp` while
/// resolving parameters (see `init_params`).
fn lame_init_qval(gfp: &mut LameGlobalFlags, gfc: &mut LameInternalFlags) {
    /* One row for each quality setting, 0 (best) to 9 (fastest).
    noise_shaping: 1 turns it on, unless the caller chose a level, and
    sets subblock_gain if the caller left it unset; 0 turns it off.
    substep: the substep_shaping, if the caller left it at 0. */
    struct Qval {
        noise_shaping: i8,
        substep: i8,
        amp: i8,
        stop: i8,
        best_huffman: i8,
        full_outer_loop: i8,
    }
    let qval: [Qval; 10] = [
        /*    ns  substep amp stop huffman outer */
        /* 0 */
        Qval {
            noise_shaping: 1,
            substep: 2,
            amp: 2,
            stop: 1,
            best_huffman: 1,
            full_outer_loop: 1,
        },
        /* 1 */
        Qval {
            noise_shaping: 1,
            substep: 2,
            amp: 2,
            stop: 1,
            best_huffman: 1,
            full_outer_loop: 0,
        },
        /* 2 */
        Qval {
            noise_shaping: 1,
            substep: 2,
            amp: 1,
            stop: 1,
            best_huffman: 1,
            full_outer_loop: 0,
        },
        /* 3 */
        Qval {
            noise_shaping: 1,
            substep: 0,
            amp: 1,
            stop: 1,
            best_huffman: 1,
            full_outer_loop: 0,
        },
        /* 4 */
        Qval {
            noise_shaping: 1,
            substep: 0,
            amp: 0,
            stop: 0,
            best_huffman: 1,
            full_outer_loop: 0,
        },
        /* 5 */
        Qval {
            noise_shaping: 1,
            substep: 0,
            amp: 0,
            stop: 0,
            best_huffman: 0,
            full_outer_loop: 0,
        },
        /* 6 */
        Qval {
            noise_shaping: 1,
            substep: 0,
            amp: 0,
            stop: 0,
            best_huffman: 0,
            full_outer_loop: 0,
        },
        /* 7 */
        Qval {
            noise_shaping: 0,
            substep: 0,
            amp: 0,
            stop: 0,
            best_huffman: 0,
            full_outer_loop: 0,
        },
        /* 8 */
        Qval {
            noise_shaping: 0,
            substep: 0,
            amp: 0,
            stop: 0,
            best_huffman: 0,
            full_outer_loop: 0,
        },
        /* 9 */
        Qval {
            noise_shaping: 0,
            substep: 0,
            amp: 0,
            stop: 0,
            best_huffman: 0,
            full_outer_loop: 0,
        },
    ];
    let cfg = &mut gfc.cfg;
    let mut q = gfp.quality;

    if !(0..=9).contains(&q) {
        q = 9;
    }
    if q == 8 {
        gfp.quality = 7;
        q = 7;
    }
    if qval[q as usize].noise_shaping != 0 {
        if cfg.noise_shaping == 0 {
            cfg.noise_shaping = 1;
        }
        if cfg.subblock_gain == -1 {
            cfg.subblock_gain = 1;
        }
    } else {
        cfg.noise_shaping = 0;
    }
    if qval[q as usize].substep != 0 && gfc.sv_qnt.substep_shaping == 0 {
        gfc.sv_qnt.substep_shaping = qval[q as usize].substep as i32;
    }
    cfg.noise_shaping_amp = qval[q as usize].amp as i32;
    cfg.noise_shaping_stop = qval[q as usize].stop as i32;
    cfg.use_best_huffman = qval[q as usize].best_huffman as i32;
    cfg.full_outer_loop = qval[q as usize].full_outer_loop as i32;
    if q == 7 && (cfg.vbr == VbrMode::vbr_mt || cfg.vbr == VbrMode::vbr_mtrh) {
        cfg.full_outer_loop = -1;
    }

    /* Amplified noise shaping degrades CBR and ABR (see lame.c:396
    for the full rationale); keep it out of those modes. VBR is
    unaffected. */
    if cfg.vbr == VbrMode::vbr_off || cfg.vbr == VbrMode::vbr_abr {
        cfg.noise_shaping_amp = NoiseShapingAmpMode::NS_AMP_ISO as i32;
    }

    /* Forecast: explicit override */
    if gfp.noise_shaping_amp >= 0 && cfg.noise_shaping != 0 {
        cfg.noise_shaping_amp = gfp.noise_shaping_amp;
    }
}

/// Port of `linear_int()` (lame.c:423).
fn linear_int(a: f64, b: f64, m: f64) -> f64 {
    a + m * (b - a)
}

/// Port of `default_lowpass()` (lame.c:440): default lowpass of a
/// VBR quality, interpolated by the quality fraction.
fn default_lowpass(x: &[i32; 11], fallback: f64, vbr_q: i32, vbr_q_frac: f32) -> f64 {
    if (0..=9).contains(&vbr_q) {
        let a = x[vbr_q as usize] as f64;
        let b = x[vbr_q as usize + 1] as f64;
        let m = vbr_q_frac as f64;
        return linear_int(a, b, m);
    }
    fallback
}

/// Port of `MIN_MEAN_BITS_PER_GRANULE` (lame.c:466): below this
/// many audio bits per granule a frame cannot hold a granule.
const MIN_MEAN_BITS_PER_GRANULE: i32 = 8;

/// Port of `mean_bits_per_granule()` (lame.c:473): audio bits a
/// frame at `kbps` leaves per granule, padding not counted.
fn mean_bits_per_granule(cfg: &SessionConfig, kbps: i32) -> i32 {
    let frame_bits = 8 * ((cfg.version + 1) * 72000 * kbps / cfg.samplerate_out);

    (frame_bits - 8 * cfg.sideinfo_len) / cfg.mode_gr
}

/// Port of `frame_has_room_for_audio()` (lame.c:481).
fn frame_has_room_for_audio(cfg: &SessionConfig) -> bool {
    mean_bits_per_granule(cfg, cfg.avg_bitrate) >= MIN_MEAN_BITS_PER_GRANULE
}

/// Port of `lowest_usable_free_format_bitrate()` (lame.c:489): the
/// lowest bitrate that would work for this sample rate and channel
/// count, or 0 if the format has none.
fn lowest_usable_free_format_bitrate(cfg: &SessionConfig) -> i32 {
    let mut kbps = 8;
    while kbps <= MAX_FREE_FORMAT_KBPS {
        if mean_bits_per_granule(cfg, kbps) >= MIN_MEAN_BITS_PER_GRANULE {
            return kbps;
        }
        kbps += 1;
    }
    0
}

/// Port of `lame_init_params()` (lame.c:577): validate the settings
/// and prepare the encoder. 0 on success, -1 if the settings cannot
/// be used or the instance was already initialized; on failure the
/// settings are restored so the caller can fix them and retry.
pub fn lame_init_params(gfp: &mut LameGlobalFlags) -> i32 {
    if is_lame_global_flags_valid(Some(gfp)) == 0 {
        return -1;
    }

    if gfp.internal_flags.is_none() {
        return -1;
    }

    match gfp.internal_flags.as_deref() {
        Some(gfc) if is_lame_internal_flags_valid(gfc) != 0 => {
            return -1; /* already initialized */
        }
        _ => {}
    }

    /* lame_set_preset() writes some of the session configuration as well.
    C shallow-copies the flags; the internal state is shared, so it is
    held aside here and only the user settings are snapshotted. */
    let internal_flags = gfp.internal_flags.take();
    let settings = gfp.clone();
    gfp.internal_flags = internal_flags;
    let config = match gfp.internal_flags.as_deref() {
        Some(gfc) => gfc.cfg,
        None => return -1,
    };
    let ret = init_params(gfp);
    if ret != 0 {
        let internal_flags = gfp.internal_flags.take();
        *gfp = settings;
        gfp.internal_flags = internal_flags;
        if let Some(gfc) = gfp.internal_flags.as_deref_mut() {
            gfc.cfg = config;
            free_init_state(gfc);
        }
    }
    ret
}

/// Port of `apply_podcast_defaults()` (lame.c:609): resolve the
/// shared FLAME CBR preset after channels and bitrate have been
/// selected, before LAME chooses its lowpass, sample rate and
/// psychoacoustic settings. Only options the caller did not set
/// explicitly are defaulted.
fn apply_podcast_defaults(gfp: &mut LameGlobalFlags, channels: i32) {
    let bitrate = gfp.brate;
    let stereo = channels == 2;
    let per_channel = bitrate / channels;
    let mut rate = gfp.samplerate_out;
    if rate == 0 {
        /* The preset is for 44.1 and 48 kHz. Input at one of them (or at
        32 kHz) keeps its rate. Input above them is resampled to the one
        it is a multiple of, or to the nearer one below it, and not left
        to a rate that LAME would pick from its lowpass. Input below
        44.1 kHz is left to LAME, which encodes it without the preset. */
        let input = gfp.samplerate_in;
        if input == 44100 || input == 48000 || input == 32000 {
            rate = input;
        } else if input > 48000 {
            rate = if input % 44100 == 0 { 44100 } else { 48000 };
        } else if input > 44100 {
            rate = 44100;
        }
        if rate != 0 {
            gfp.samplerate_out = rate;
        }
    }
    if gfp.quality < 0 {
        gfp.quality = 2;
    }

    // ENCODER_DEFAULT(field, value) / FLAME_DEFAULT(field, value):
    // set only if the caller did not set the option explicitly.
    macro_rules! encoder_default {
        ($field:ident, $value:expr) => {
            if !gfp.podcast_option_set.$field {
                gfp.$field = $value;
            }
        };
    }
    macro_rules! flame_default {
        ($field:ident, $value:expr) => {
            if gfp.flame_option_set.$field == Default::default() {
                gfp.flame.$field = $value;
            }
        };
    }

    encoder_default!(cbr_keep_bit_budget, 1);
    encoder_default!(noise_shaping_amp, 1);
    if stereo {
        encoder_default!(near_mono_side_reduction, 1);
    }
    if rate != 44100 && rate != 48000 {
        return;
    }
    if stereo && bitrate >= 128 {
        encoder_default!(quant_comp, 3);
    }
    if per_channel <= 64 {
        let high_profile = stereo
            && (bitrate == 64 || bitrate == 80)
            && (gfp.flame_option_set.stereo_air == 0 || gfp.flame.stereo_air != 0);
        if high_profile {
            encoder_default!(lowpassfreq, if bitrate == 64 { 18500 } else { 19000 });
            encoder_default!(lowpasswidth, 1000);
        } else {
            encoder_default!(
                lowpassfreq,
                if per_channel < 40 {
                    17500
                } else if per_channel < 48 {
                    18500
                } else {
                    20000
                }
            );
            encoder_default!(lowpasswidth, 2000);
        }
        encoder_default!(hf_masking_cap_freq, 3000.0);
        encoder_default!(
            attackthre,
            if per_channel < 56 {
                15.0
            } else if per_channel < 64 {
                8.0
            } else {
                6.0
            }
        );
    }
    if per_channel > 160 {
        return;
    }
    encoder_default!(
        hf_masking_cap_db,
        if per_channel <= 64 { -12.0 } else { -9.0 }
    );
    encoder_default!(msfix, 0.0);
    flame_default!(enabled, 1);
    flame_default!(lookahead, LAME_FLAME_LOOKAHEAD_FRAMES);
    flame_default!(rdoq, 1);
    flame_default!(sf_polish, 2);
    flame_default!(short_rdoq, 1);
    flame_default!(scfsi_polish, 1);
    flame_default!(start_stop_fold, 1);
    /* Off: Chrome's MP3 decoder renders mixed short blocks as full-scale bursts. */
    flame_default!(mixed_blocks, 0);
    flame_default!(side_kappa, 0.0);
    flame_default!(mask_tonal, 8.0);
    flame_default!(w3_scale, -1.0);

    if stereo && (bitrate == 64 || bitrate == 80) {
        flame_default!(stereo_air, 1);
    }

    if per_channel <= 24 {
        flame_default!(alpha, 0.25);
        flame_default!(p, 0.93);
        flame_default!(p_hi, 1.29);
        flame_default!(hyst, 0.35);
        flame_default!(tilt, 1.6);
        flame_default!(hole_lam_cap, 0.006);
        flame_default!(side_hfcap, -9.0);
        flame_default!(side_kappa_mid, 0.5);
        flame_default!(side_mask, -24.0);
        flame_default!(air_mono, 0.75);
        flame_default!(air_target, 0.95);
        flame_default!(quad_bias, 3.0);
        flame_default!(short_air, 0.55);
        flame_default!(c1_fill, 1);
    } else if per_channel <= 32 {
        flame_default!(alpha, 0.30);
        flame_default!(alpha_band, 0.2262);
        flame_default!(p, 0.9138);
        flame_default!(p_hi, 1.3600);
        flame_default!(kappa, 0.9800);
        flame_default!(hole_lam_cap, 0.006);
        flame_default!(hole_db, 5.776);
        flame_default!(hole_p, 1.5);
        flame_default!(tilt, 1.5);
        flame_default!(hyst, 0.35);
        flame_default!(side_hfcap, -9.0);
        flame_default!(side_kappa_mid, 0.5);
        flame_default!(air_mono, 0.75);
        flame_default!(air_target, 0.95);
        flame_default!(quad_bias, 3.0);
        flame_default!(short_air, 0.55);
        flame_default!(c1_fill, 1);
    } else if per_channel <= 40 {
        flame_default!(alpha, 0.35);
        flame_default!(alpha_band, 0.2511);
        flame_default!(p, 0.9193);
        flame_default!(p_hi, 1.2874);
        flame_default!(hole_lam_cap, 0.006);
        flame_default!(hole_db, 5.776);
        flame_default!(hole_p, 1.5);
        flame_default!(tilt, 1.2);
        flame_default!(hyst, 0.35);
        flame_default!(side_hfcap, -8.0);
        flame_default!(side_kappa_mid, 0.5);
        flame_default!(air_mono, 0.65);
        flame_default!(air_target, 0.94);
        flame_default!(quad_bias, 3.0);
        flame_default!(short_air, 0.55);
        flame_default!(c1_fill, 1);
    } else if per_channel <= 48 {
        flame_default!(alpha_band, 0.2410);
        flame_default!(p, 0.9187);
        flame_default!(p_hi, 1.3011);
        flame_default!(hole_lam_cap, 0.006);
        flame_default!(hole_db, 5.866);
        flame_default!(hole_p, 1.5);
        flame_default!(tilt, if stereo { 1.0 } else { 1.2 });
        flame_default!(hyst, 0.35);
        flame_default!(side_hfcap, -8.0);
        flame_default!(side_kappa_mid, 0.35);
        flame_default!(air_mono, 0.65);
        flame_default!(air_target, 0.94);
        flame_default!(quad_bias, 3.0);
        flame_default!(short_air, 0.55);
        flame_default!(c1_fill, 1);
    } else {
        flame_default!(hf_offset, if per_channel <= 64 { -2.0 } else { -3.0 });
        flame_default!(fine, 0.001);
        flame_default!(side_mask, -36.0);
        flame_default!(side_hfcap, if per_channel <= 64 { -8.0 } else { 0.0 });
        flame_default!(hole_lam_cap, if per_channel <= 64 { 0.006 } else { 0.005 });
        if per_channel <= 64 {
            flame_default!(alpha_band, 0.29);
            flame_default!(p, 0.98);
            flame_default!(p_hi, 1.28);
            flame_default!(hole_db, 6.0);
            flame_default!(hole_p, 1.5);
            flame_default!(hyst, 0.35);
            flame_default!(tilt, if stereo { 0.6 } else { 0.8 });
        }
    }
}

/// Port of `init_params()` (lame.c:787), the body of
/// `lame_init_params`. The internal flags are held in `slot`
/// (outside `gfp`) while parameters resolve, and put back into
/// `gfp` for the calls that take the whole instance
/// (`apply_preset`, the `lame_set_*`/`lame_get_*` accessors,
/// `lame_init_bitstream`, `psymodel_init`); `cfg` is a local copy
/// synced around those calls, as C aliases `&gfc->cfg`.
fn init_params(gfp: &mut LameGlobalFlags) -> i32 {
    let mut slot = gfp.internal_flags.take();
    let ret = init_params_inner(gfp, &mut slot);
    if gfp.internal_flags.is_none() {
        gfp.internal_flags = slot;
    }
    ret
}

fn init_params_inner(gfp: &mut LameGlobalFlags, slot: &mut Option<Box<LameInternalFlags>>) -> i32 {
    macro_rules! gfc {
        () => {
            match slot.as_deref_mut() {
                Some(gfc) => gfc,
                None => return -1,
            }
        };
    }
    macro_rules! with_internal {
        ($call:expr) => {{
            gfp.internal_flags = slot.take();
            let ret = $call;
            *slot = gfp.internal_flags.take();
            ret
        }};
    }

    /* start updating lame internal flags */
    gfc!().class_id = LAME_ID as u64;
    gfc!().lame_init_params_successful = 0; /* will be set to one, when we get through until the end */

    if gfp.samplerate_in < 1 {
        return -1; /* input sample rate makes no sense */
    }
    if gfp.num_channels < 1 || 2 < gfp.num_channels {
        return -1; /* number of input channels makes no sense */
    }
    if gfp.samplerate_out != 0 {
        let mut v = 0;
        if SmpFrqIndex(gfp.samplerate_out, &mut v) < 0 {
            return -1; /* output sample rate makes no sense */
        }
    }

    let mut cfg = gfc!().cfg;

    cfg.enforce_min_bitrate = gfp.VBR_hard_min;
    cfg.analysis = gfp.analysis;
    if cfg.analysis != 0 {
        gfp.write_lame_tag = 0;
    }

    /* some file options not allowed if output is: not specified or stdout */
    if gfc!().pinfo.is_some() {
        gfp.write_lame_tag = 0; /* disable Xing VBR tag */
    }

    /* report functions */
    gfc!().report_msg = gfp.report.msgf;
    gfc!().report_dbg = gfp.report.debugf;
    gfc!().report_err = gfp.report.errorf;

    /* CPU feature probes; a request for no vector routines also
    stops the processor being asked (lame.c:840). */
    if gfp.vector_routines_request != VectorImpl::VECTOR_IMPL_NONE as i32
        && gfp.asm_optimizations.sse
    {
        gfc!().CPU_features.SSE2 = has_SSE2() != 0;
        gfc!().CPU_features.AVX2 = gfp.asm_optimizations.avx2 && has_AVX2() != 0;
        gfc!().CPU_features.AVX512 = gfp.asm_optimizations.avx2 && has_AVX512() != 0;
    } else {
        gfc!().CPU_features.SSE2 = false;
        gfc!().CPU_features.AVX2 = false;
        gfc!().CPU_features.AVX512 = false;
    }
    gfc!().CPU_features.NEON =
        gfp.vector_routines_request != VectorImpl::VECTOR_IMPL_NONE as i32 && has_NEON() != 0;

    /* One decision, here, before anything asks. */
    vector_impl_init(gfc!(), gfp.vector_routines_request);

    cfg.vbr = gfp.VBR;
    cfg.error_protection = gfp.error_protection;
    cfg.copyright = gfp.copyright;
    cfg.original = gfp.original;
    cfg.extension = gfp.extension;
    cfg.emphasis = gfp.emphasis;

    cfg.channels_in = gfp.num_channels;
    if cfg.channels_in == 1 {
        gfp.mode = MpegMode::MONO;
    }
    cfg.channels_out = if gfp.mode == MpegMode::MONO { 1 } else { 2 };
    if gfp.mode != MpegMode::JOINT_STEREO {
        gfp.force_ms = 0; /* forced mid/side stereo for j-stereo only */
    }
    cfg.force_ms = gfp.force_ms;

    if cfg.vbr == VbrMode::vbr_off && gfp.VBR_mean_bitrate_kbps != 128 && gfp.brate == 0 {
        gfp.brate = gfp.VBR_mean_bitrate_kbps;
    }

    match cfg.vbr {
        VbrMode::vbr_off | VbrMode::vbr_mtrh | VbrMode::vbr_mt => {
            /* these modes can handle free format condition */
        }
        _ => {
            gfp.free_format = 0; /* mode can't be mixed with free format */
        }
    }

    cfg.free_format = gfp.free_format;

    if cfg.vbr == VbrMode::vbr_off && gfp.brate == 0 {
        /* no bitrate or compression ratio specified, use 11.025 */
        if eq(gfp.compression_ratio as f64, 0.0) {
            gfp.compression_ratio = 11.025; /* rate to compress a CD down to exactly 128000 bps */
        }
    }

    /* find bitrate if user specify a compression ratio */
    if cfg.vbr == VbrMode::vbr_off && gfp.compression_ratio > 0.0 {
        if gfp.samplerate_out == 0 {
            gfp.samplerate_out = map2MP3Frequency((0.97 * gfp.samplerate_in as f64) as i32);
            /* round up with a margin of 3% */
        }

        /* choose a bitrate for the output samplerate which achieves
         * specified compression ratio
         */
        {
            /* a small enough ratio asks for more kbit/s than an int holds;
            cap it where bits per second still fit */
            let kbps = gfp.samplerate_out as f64 * 16.0 * cfg.channels_out as f64
                / (1.0e3 * gfp.compression_ratio as f64);
            gfp.brate = if kbps < (i32::MAX / 1000) as f64 {
                kbps as i32
            } else {
                i32::MAX / 1000
            };
        }

        /* we need the version for the bitrate table look up */
        cfg.samplerate_index = SmpFrqIndex(gfp.samplerate_out, &mut cfg.version);
        debug_assert!(cfg.samplerate_index >= 0);

        if cfg.free_format == 0 {
            /* for non Free Format find the nearest allowed bitrate */
            gfp.brate = FindNearestBitrate(gfp.brate, cfg.version, gfp.samplerate_out);
        }
    }
    if cfg.vbr == VbrMode::vbr_off && (gfp.flame_option_set.enabled == 0 || gfp.flame.enabled != 0)
    {
        apply_podcast_defaults(gfp, cfg.channels_out);
    }

    /* A free format bitrate above MAX_FREE_FORMAT_KBPS is encoded at that
    limit. A negative one becomes 0, which the check for room in a
    frame refuses. */
    if cfg.free_format != 0 {
        gfp.brate = Max(0, Min(gfp.brate, MAX_FREE_FORMAT_KBPS));
    }
    if gfp.samplerate_out != 0 {
        if gfp.samplerate_out < 16000 {
            gfp.VBR_mean_bitrate_kbps = Max(gfp.VBR_mean_bitrate_kbps, 8);
            gfp.VBR_mean_bitrate_kbps = Min(gfp.VBR_mean_bitrate_kbps, 64);
        } else if gfp.samplerate_out < 32000 {
            gfp.VBR_mean_bitrate_kbps = Max(gfp.VBR_mean_bitrate_kbps, 8);
            gfp.VBR_mean_bitrate_kbps = Min(gfp.VBR_mean_bitrate_kbps, 160);
        } else {
            gfp.VBR_mean_bitrate_kbps = Max(gfp.VBR_mean_bitrate_kbps, 32);
            gfp.VBR_mean_bitrate_kbps = Min(gfp.VBR_mean_bitrate_kbps, 320);
        }
    }
    /* WORK IN PROGRESS */
    /* mapping VBR scale to internal VBR quality settings */
    if gfp.samplerate_out == 0 && (cfg.vbr == VbrMode::vbr_mt || cfg.vbr == VbrMode::vbr_mtrh) {
        let qval: f32 = gfp.VBR_q as f32 + gfp.VBR_q_frac;
        struct QMap {
            sr_a: i32,
            qa: f32,
            qb: f32,
            ta: f32,
            tb: f32,
        }
        let m: [QMap; 9] = [
            QMap {
                sr_a: 48000,
                qa: 0.0,
                qb: 6.5,
                ta: 0.0,
                tb: 6.5,
            },
            QMap {
                sr_a: 44100,
                qa: 0.0,
                qb: 6.5,
                ta: 0.0,
                tb: 6.5,
            },
            QMap {
                sr_a: 32000,
                qa: 6.5,
                qb: 8.0,
                ta: 5.2,
                tb: 6.5,
            },
            QMap {
                sr_a: 24000,
                qa: 8.0,
                qb: 8.5,
                ta: 5.2,
                tb: 6.0,
            },
            QMap {
                sr_a: 22050,
                qa: 8.5,
                qb: 9.01,
                ta: 5.2,
                tb: 6.5,
            },
            QMap {
                sr_a: 16000,
                qa: 9.01,
                qb: 9.4,
                ta: 4.9,
                tb: 6.5,
            },
            QMap {
                sr_a: 12000,
                qa: 9.4,
                qb: 9.6,
                ta: 4.5,
                tb: 6.0,
            },
            QMap {
                sr_a: 11025,
                qa: 9.6,
                qb: 9.9,
                ta: 5.1,
                tb: 6.5,
            },
            QMap {
                sr_a: 8000,
                qa: 9.9,
                qb: 10.0,
                ta: 4.9,
                tb: 6.5,
            },
        ];
        let mut i = 2;
        while i < m.len() as i32 {
            let mi = &m[i as usize];
            if gfp.samplerate_in == mi.sr_a && qval < mi.qa {
                {
                    let mut d = (qval / mi.qa) as f64;
                    d *= mi.ta as f64;
                    gfp.VBR_q = d as i32;
                    gfp.VBR_q_frac = (d - gfp.VBR_q as f64) as f32;
                }
            }
            if gfp.samplerate_in >= mi.sr_a && mi.qa <= qval && qval < mi.qb {
                {
                    let q_ = mi.qb - mi.qa;
                    let t_ = mi.tb - mi.ta;
                    let d = (mi.ta + t_ * (qval - mi.qa) / q_) as f64;
                    gfp.VBR_q = d as i32;
                    gfp.VBR_q_frac = (d - gfp.VBR_q as f64) as f32;
                    gfp.samplerate_out = mi.sr_a;
                    if gfp.lowpassfreq == 0 {
                        gfp.lowpassfreq = -1;
                    }
                    break;
                }
            }
            i += 1;
        }
    }

    /****************************************************************/
    /* if a filter has not been enabled, see if we should add one: */
    /****************************************************************/
    if gfp.lowpassfreq == 0 {
        let mut lowpass: f64 = 16000.0;
        let mut highpass: f64 = 0.0;

        match cfg.vbr {
            VbrMode::vbr_off => {
                optimum_bandwidth(&mut lowpass, &mut highpass, gfp.brate);
            }
            VbrMode::vbr_abr => {
                optimum_bandwidth(&mut lowpass, &mut highpass, gfp.VBR_mean_bitrate_kbps);
            }
            VbrMode::vbr_rh => {
                let x: [i32; 11] = [
                    19500, 19000, 18600, 18000, 17500, 16000, 15600, 14900, 12500, 10000, 3950,
                ];
                lowpass = default_lowpass(&x, 19500.0, gfp.VBR_q, gfp.VBR_q_frac);
            }
            VbrMode::vbr_mtrh | VbrMode::vbr_mt => {
                let x: [i32; 11] = [
                    24000, 19500, 18500, 18000, 17500, 17000, 16500, 15600, 15200, 7230, 3950,
                ];
                lowpass = default_lowpass(&x, 21500.0, gfp.VBR_q, gfp.VBR_q_frac);
            }
            _ => {
                let x: [i32; 11] = [
                    19500, 19000, 18500, 18000, 17500, 16500, 15500, 14500, 12500, 9500, 3950,
                ];
                lowpass = default_lowpass(&x, 19500.0, gfp.VBR_q, gfp.VBR_q_frac);
            }
        }

        if gfp.mode == MpegMode::MONO
            && (cfg.vbr == VbrMode::vbr_off || cfg.vbr == VbrMode::vbr_abr)
        {
            lowpass *= 1.5;
        }

        gfp.lowpassfreq = lowpass as i32;
    }

    if gfp.samplerate_out == 0 {
        if gfp.lowpassfreq > gfp.samplerate_in / 2 {
            gfp.lowpassfreq = gfp.samplerate_in / 2;
        }
        gfp.samplerate_out = optimum_samplefreq(gfp.lowpassfreq, gfp.samplerate_in);
    }
    if cfg.vbr == VbrMode::vbr_mt || cfg.vbr == VbrMode::vbr_mtrh {
        gfp.lowpassfreq = Min(24000, gfp.lowpassfreq);
    } else {
        gfp.lowpassfreq = Min(20500, gfp.lowpassfreq);
    }
    gfp.lowpassfreq = Min(gfp.samplerate_out / 2, gfp.lowpassfreq);

    if cfg.vbr == VbrMode::vbr_off && gfp.brate > 0 {
        gfp.compression_ratio = (gfp.samplerate_out as f64 * 16.0 * cfg.channels_out as f64
            / (1.0e3 * gfp.brate as f64)) as f32;
    }
    if cfg.vbr == VbrMode::vbr_abr {
        gfp.compression_ratio = (gfp.samplerate_out as f64 * 16.0 * cfg.channels_out as f64
            / (1.0e3 * gfp.VBR_mean_bitrate_kbps as f64)) as f32;
    }

    cfg.disable_reservoir = gfp.disable_reservoir;
    cfg.lowpassfreq = gfp.lowpassfreq;
    cfg.highpassfreq = gfp.highpassfreq;
    cfg.samplerate_in = gfp.samplerate_in;
    cfg.samplerate_out = gfp.samplerate_out;
    /* What an encode call and the flush return grows with the upsampling
    ratio; past this one the buffer sizes lame.h gives no longer hold. */
    if cfg.samplerate_out as f64 > MAX_UPSAMPLING_RATIO as f64 * cfg.samplerate_in as f64 {
        lame_errorf(
            Some(gfc!()),
            &format!(
                "Error: an input sample rate of {} Hz cannot be resampled to {} Hz, more than {} times as high\n",
                cfg.samplerate_in, cfg.samplerate_out, MAX_UPSAMPLING_RATIO
            ),
        );
        gfc!().cfg = cfg;
        return -1;
    }
    cfg.mode_gr = if cfg.samplerate_out <= 24000 { 1 } else { 2 }; /* Number of granules per frame */

    debug_assert!(gfp.VBR_q <= 9);
    debug_assert!(gfp.VBR_q >= 0);
    match cfg.vbr {
        VbrMode::vbr_mt | VbrMode::vbr_rh | VbrMode::vbr_mtrh => {
            /*numbers are a bit strange, but they determine the lowpass value */
            let cmp: [FLOAT; 10] = [5.7, 6.5, 7.3, 8.2, 10.0, 11.9, 13.0, 14.0, 15.0, 16.5];
            if !(0..=9).contains(&gfp.VBR_q) {
                /* C reads cmp[] out of bounds; the setters clamp VBR_q. */
                gfc!().cfg = cfg;
                return -1;
            }
            gfp.compression_ratio = cmp[gfp.VBR_q as usize];
        }
        VbrMode::vbr_abr => {
            gfp.compression_ratio = (cfg.samplerate_out as f64 * 16.0 * cfg.channels_out as f64
                / (1.0e3 * gfp.VBR_mean_bitrate_kbps as f64))
                as f32;
        }
        _ => {
            if gfp.brate > 0 {
                gfp.compression_ratio = (cfg.samplerate_out as f64 * 16.0 * cfg.channels_out as f64
                    / (1.0e3 * gfp.brate as f64)) as f32;
            }
        }
    }

    /* mode = NOT_SET (not set by user) or
     * mode = MONO (because of only 1 input channel).
     * If mode has not been set, then select J-STEREO
     */
    if gfp.mode == MpegMode::NOT_SET {
        gfp.mode = MpegMode::JOINT_STEREO;
    }

    cfg.mode = gfp.mode;

    /* apply user driven high pass filter */
    if cfg.highpassfreq > 0 {
        cfg.highpass1 = (2.0 * cfg.highpassfreq as f64) as FLOAT;

        if gfp.highpasswidth >= 0 {
            cfg.highpass2 = (2.0 * (cfg.highpassfreq + gfp.highpasswidth) as f64) as FLOAT;
        } else {
            /* 0% above on default */
            cfg.highpass2 = ((1.0 + 0.00) * 2.0 * cfg.highpassfreq as f64) as FLOAT;
        }

        cfg.highpass1 /= cfg.samplerate_out as FLOAT;
        cfg.highpass2 /= cfg.samplerate_out as FLOAT;
    } else {
        cfg.highpass1 = 0.0;
        cfg.highpass2 = 0.0;
    }
    /* apply user driven low pass filter */
    cfg.lowpass1 = 0.0;
    cfg.lowpass2 = 0.0;
    if cfg.lowpassfreq > 0 && cfg.lowpassfreq < (cfg.samplerate_out / 2) {
        cfg.lowpass2 = (2.0 * cfg.lowpassfreq as f64) as FLOAT;
        if gfp.lowpasswidth >= 0 {
            cfg.lowpass1 = (2.0 * (cfg.lowpassfreq - gfp.lowpasswidth) as f64) as FLOAT;
            if cfg.lowpass1 < 0.0 {
                /* has to be >= 0 */
                cfg.lowpass1 = 0.0;
            }
        } else {
            /* 0% below on default */
            cfg.lowpass1 = ((1.0 - 0.00) * 2.0 * cfg.lowpassfreq as f64) as FLOAT;
        }
        cfg.lowpass1 /= cfg.samplerate_out as FLOAT;
        cfg.lowpass2 /= cfg.samplerate_out as FLOAT;
    }

    /**********************************************************************/
    /* compute info needed for polyphase filter (filter type==0, default) */
    /**********************************************************************/
    gfc!().cfg = cfg;
    lame_init_params_ppflt(gfc!());
    cfg = gfc!().cfg;

    /*******************************************************
     * samplerate and bitrate index
     *******************************************************/
    cfg.samplerate_index = SmpFrqIndex(cfg.samplerate_out, &mut cfg.version);
    debug_assert!(cfg.samplerate_index >= 0);

    if cfg.vbr == VbrMode::vbr_off {
        if cfg.free_format != 0 {
            gfc!().ov_enc.bitrate_index = 0;
        } else {
            gfp.brate = FindNearestBitrate(gfp.brate, cfg.version, cfg.samplerate_out);
            gfc!().ov_enc.bitrate_index = BitrateIndex(gfp.brate, cfg.version, cfg.samplerate_out);
        }
    } else {
        gfc!().ov_enc.bitrate_index = 1;
    }

    gfc!().cfg = cfg;
    if init_bit_stream_w(gfc!()) != 0 {
        return -1;
    }
    cfg = gfc!().cfg;

    let j = cfg.samplerate_index + (3 * cfg.version) + 6 * i32::from(cfg.samplerate_out < 16000);
    if !(0..sfBandIndex.len() as i32).contains(&j) {
        /* C reads sfBandIndex[] out of bounds for a bad samplerate. */
        gfc!().cfg = cfg;
        return -1;
    }
    let mut i = 0;
    while i < SBMAX_l as i32 + 1 {
        gfc!().scalefac_band.l[i as usize] = sfBandIndex[j as usize].l[i as usize];
        i += 1;
    }

    let mut i = 0;
    while i < PSFB21 as i32 + 1 {
        let size = (gfc!().scalefac_band.l[22] - gfc!().scalefac_band.l[21]) / PSFB21 as i32;
        let start = gfc!().scalefac_band.l[21] + i * size;
        gfc!().scalefac_band.psfb21[i as usize] = start;
        i += 1;
    }
    gfc!().scalefac_band.psfb21[PSFB21] = SAMPLES_PER_GRANULE as i32;

    let mut i = 0;
    while i < SBMAX_s as i32 + 1 {
        gfc!().scalefac_band.s[i as usize] = sfBandIndex[j as usize].s[i as usize];
        i += 1;
    }

    let mut i = 0;
    while i < PSFB12 as i32 + 1 {
        let size = (gfc!().scalefac_band.s[13] - gfc!().scalefac_band.s[12]) / PSFB12 as i32;
        let start = gfc!().scalefac_band.s[12] + i * size;
        gfc!().scalefac_band.psfb12[i as usize] = start;
        i += 1;
    }
    gfc!().scalefac_band.psfb12[PSFB12] = 192;

    /* determine the mean bitrate for main data */
    if cfg.mode_gr == 2 {
        /* MPEG 1 */
        cfg.sideinfo_len = if cfg.channels_out == 1 {
            4 + 17
        } else {
            4 + 32
        };
    } else {
        /* MPEG 2 */
        cfg.sideinfo_len = if cfg.channels_out == 1 { 4 + 9 } else { 4 + 17 };
    }

    if cfg.error_protection != 0 {
        cfg.sideinfo_len += 2;
    }

    {
        let mut k = 0;
        while k < 19 {
            gfc!().sv_enc.pefirbuf[k as usize] = (700 * cfg.mode_gr * cfg.channels_out) as FLOAT;
            k += 1;
        }
    }

    match cfg.vbr {
        VbrMode::vbr_mt | VbrMode::vbr_mtrh => {
            if gfp.strict_ISO < 0 {
                gfp.strict_ISO = BufferConstraint::MDB_MAXIMUM as i32;
            }
            if gfp.useTemporal < 0 {
                gfp.useTemporal = 0; /* off by default for this VBR mode */
            }

            gfc!().cfg = cfg;
            let preset = PresetMode::V0 as i32 - 10 * gfp.VBR_q;
            let _ = with_internal!(crate::presets::apply_preset(gfp, preset, 0));
            cfg = gfc!().cfg;
            /*  The newer VBR code supports only a limited
              subset of quality levels:
              9-5=5 are the same, uses x^3/4 quantization
              4-0=0 are the same  5 plus best huffman divide code
            */
            if gfp.quality < 0 {
                gfp.quality = LAME_DEFAULT_QUALITY;
            }
            if gfp.quality < 5 {
                gfp.quality = 0;
            }
            if gfp.quality > 7 {
                gfp.quality = 7;
            }

            /*  sfb21 extra only with MPEG-1 at higher sampling rates
             */
            if gfp.experimentalY != 0 {
                gfc!().sv_qnt.sfb21_extra = 0;
            } else {
                gfc!().sv_qnt.sfb21_extra = i32::from(cfg.samplerate_out > 44000);
            }
        }
        VbrMode::vbr_rh => {
            gfc!().cfg = cfg;
            let preset = PresetMode::V0 as i32 - 10 * gfp.VBR_q;
            let _ = with_internal!(crate::presets::apply_preset(gfp, preset, 0));
            cfg = gfc!().cfg;

            /*  sfb21 extra only with MPEG-1 at higher sampling rates
             */
            if gfp.experimentalY != 0 {
                gfc!().sv_qnt.sfb21_extra = 0;
            } else {
                gfc!().sv_qnt.sfb21_extra = i32::from(cfg.samplerate_out > 44000);
            }

            /*  VBR needs at least the output of GPSYCHO,
              so we have to garantee that by setting a minimum
              quality level, actually level 6 does it.
              down to level 6
            */
            if gfp.quality > 6 {
                gfp.quality = 6;
            }

            if gfp.quality < 0 {
                gfp.quality = LAME_DEFAULT_QUALITY;
            }
        }
        _ => {
            /* cbr/abr */
            /*  no sfb21 extra with CBR code
             */
            gfc!().sv_qnt.sfb21_extra = 0;

            if gfp.quality < 0 {
                gfp.quality = LAME_DEFAULT_QUALITY;
            }

            gfc!().cfg = cfg;
            if cfg.vbr == VbrMode::vbr_off {
                let brate = gfp.brate;
                let _ = with_internal!(crate::set_get::lame_set_VBR_mean_bitrate_kbps(gfp, brate));
            }
            /* second, set parameters depending on bitrate */
            let mean_bitrate = gfp.VBR_mean_bitrate_kbps;
            let _ = with_internal!(crate::presets::apply_preset(gfp, mean_bitrate, 0));
            cfg = gfc!().cfg;
            gfp.VBR = cfg.vbr;
        }
    }

    /*initialize default values common for all modes */

    gfc!().sv_qnt.mask_adjust = gfp.maskingadjust;
    gfc!().sv_qnt.mask_adjust_short = gfp.maskingadjust_short;

    /*  just another daily changing developer switch  */
    if gfp.tune != 0 {
        gfc!().sv_qnt.mask_adjust += gfp.tune_value_a;
        gfc!().sv_qnt.mask_adjust_short += gfp.tune_value_a;
    }

    if cfg.vbr != VbrMode::vbr_off {
        /* choose a min/max bitrate for VBR */
        /* if the user didn't specify VBR_max_bitrate: */
        cfg.vbr_min_bitrate_index = 1; /* default: allow   8 kbps (MPEG-2) or  32 kbps (MPEG-1) */
        cfg.vbr_max_bitrate_index = 14; /* default: allow 160 kbps (MPEG-2) or 320 kbps (MPEG-1) */
        if cfg.samplerate_out < 16000 {
            cfg.vbr_max_bitrate_index = 8; /* default: allow 64 kbps (MPEG-2.5) */
        }
        if gfp.VBR_min_bitrate_kbps != 0 {
            gfp.VBR_min_bitrate_kbps =
                FindNearestBitrate(gfp.VBR_min_bitrate_kbps, cfg.version, cfg.samplerate_out);
            cfg.vbr_min_bitrate_index =
                BitrateIndex(gfp.VBR_min_bitrate_kbps, cfg.version, cfg.samplerate_out);
        }
        if gfp.VBR_max_bitrate_kbps != 0 {
            gfp.VBR_max_bitrate_kbps =
                FindNearestBitrate(gfp.VBR_max_bitrate_kbps, cfg.version, cfg.samplerate_out);
            cfg.vbr_max_bitrate_index =
                BitrateIndex(gfp.VBR_max_bitrate_kbps, cfg.version, cfg.samplerate_out);
        }
        gfp.VBR_min_bitrate_kbps =
            bitrate_table[cfg.version as usize][cfg.vbr_min_bitrate_index as usize];
        gfp.VBR_max_bitrate_kbps =
            bitrate_table[cfg.version as usize][cfg.vbr_max_bitrate_index as usize];
        if cfg.vbr_min_bitrate_index > cfg.vbr_max_bitrate_index {
            lame_errorf(
                Some(gfc!()),
                &format!(
                    "Error: the minimum bitrate of {} kbps is above the maximum of {} kbps\n",
                    gfp.VBR_min_bitrate_kbps, gfp.VBR_max_bitrate_kbps
                ),
            );
            gfc!().cfg = cfg;
            return -1;
        }
        gfp.VBR_mean_bitrate_kbps = Min(
            bitrate_table[cfg.version as usize][cfg.vbr_max_bitrate_index as usize],
            gfp.VBR_mean_bitrate_kbps,
        );
        gfp.VBR_mean_bitrate_kbps = Max(
            bitrate_table[cfg.version as usize][cfg.vbr_min_bitrate_index as usize],
            gfp.VBR_mean_bitrate_kbps,
        );
    }

    cfg.preset = gfp.preset;
    cfg.write_lame_tag = gfp.write_lame_tag;
    gfc!().sv_qnt.substep_shaping = gfp.substep_shaping;
    cfg.noise_shaping = gfp.noise_shaping;
    cfg.subblock_gain = gfp.subblock_gain;
    cfg.use_best_huffman = gfp.use_best_huffman;
    cfg.avg_bitrate = gfp.brate;
    cfg.vbr_avg_bitrate_kbps = gfp.VBR_mean_bitrate_kbps;
    cfg.compression_ratio = gfp.compression_ratio;

    /* A free format bitrate is the caller's own number rather than one
    from the standard's tables; check a frame that size can hold a
    frame at all (lame.c:1337). */
    if cfg.free_format != 0 && !frame_has_room_for_audio(&cfg) {
        let lowest = lowest_usable_free_format_bitrate(&cfg);

        if lowest > 0 {
            lame_errorf(
                Some(gfc!()),
                &format!(
                    "Error: a free format stream at {} Hz with {} channel(s) cannot be encoded at {} kbit/s - a frame that size has no room for audio beside its own side information. The lowest usable bitrate here is {} kbit/s.\n",
                    cfg.samplerate_out, cfg.channels_out, cfg.avg_bitrate, lowest
                ),
            );
        } else {
            lame_errorf(
                Some(gfc!()),
                &format!(
                    "Error: a free format stream at {} Hz with {} channel(s) cannot be encoded at any bitrate this format allows.\n",
                    cfg.samplerate_out, cfg.channels_out
                ),
            );
        }
        gfc!().cfg = cfg;
        return -1;
    }

    /* initialize internal qval settings */
    gfc!().cfg = cfg;
    lame_init_qval(gfp, gfc!());
    cfg = gfc!().cfg;

    /*  automatic ATH adjustment on
     */
    if gfp.athaa_type < 0 {
        gfp.athaa_type = 3;
    }
    match gfc!().ATH.as_deref_mut() {
        Some(ath) => ath.use_adjust = gfp.athaa_type,
        None => {
            gfc!().cfg = cfg;
            return -1;
        }
    }

    /* initialize internal adaptive ATH settings  -jd */
    let aa_sensitivity_p = 10.0f64.powf(gfp.athaa_sensitivity as f64 / -10.0) as FLOAT;
    if let Some(ath) = gfc!().ATH.as_deref_mut() {
        ath.aa_sensitivity_p = aa_sensitivity_p;
    }

    if gfp.short_blocks == ShortBlock::short_block_not_set {
        gfp.short_blocks = ShortBlock::short_block_allowed;
    }

    /* Many hardware decoders cannot handle uncoupled short blocks in
    regular stereo; coupling makes no sense for mono (lame.c:1392). */
    if gfp.short_blocks == ShortBlock::short_block_allowed
        && (cfg.mode == MpegMode::JOINT_STEREO || cfg.mode == MpegMode::STEREO)
    {
        gfp.short_blocks = ShortBlock::short_block_coupled;
    }

    cfg.short_blocks = gfp.short_blocks;

    gfc!().cfg = cfg;
    if with_internal!(crate::set_get::lame_get_quant_comp(gfp)) < 0 {
        let _ = with_internal!(crate::set_get::lame_set_quant_comp(gfp, 1));
    }
    if with_internal!(crate::set_get::lame_get_quant_comp_short(gfp)) < 0 {
        let _ = with_internal!(crate::set_get::lame_set_quant_comp_short(gfp, 0));
    }

    if with_internal!(crate::set_get::lame_get_msfix(gfp)) < 0.0 {
        with_internal!(crate::set_get::lame_set_msfix(gfp, 0.0));
    }

    /* select psychoacoustic model */
    let exp_nspsytune = with_internal!(crate::set_get::lame_get_exp_nspsytune(gfp));
    let _ = with_internal!(crate::set_get::lame_set_exp_nspsytune(
        gfp,
        exp_nspsytune | 1
    ));
    cfg = gfc!().cfg;

    if gfp.ATHtype < 0 {
        gfp.ATHtype = 4;
    }

    if gfp.ATHcurve < 0.0 {
        gfp.ATHcurve = 4.0;
    }

    if gfp.interChRatio < 0.0 {
        gfp.interChRatio = 0.0;
    }

    if gfp.useTemporal < 0 {
        gfp.useTemporal = 1; /* on by default */
    }

    cfg.interChRatio = gfp.interChRatio;
    cfg.msfix = gfp.msfix;
    cfg.hf_masking_cap = if gfp.hf_masking_cap_db < 0.0 {
        10.0f32.powf(gfp.hf_masking_cap_db * 0.1f32)
    } else {
        0.0
    };
    cfg.hf_masking_cap_freq = gfp.hf_masking_cap_freq;
    cfg.near_mono_side_reduction = gfp.near_mono_side_reduction;
    cfg.cbr_keep_bit_budget = gfp.cbr_keep_bit_budget;
    cfg.flame = gfp.flame;
    cfg.flame.lookahead = cfg.flame.lookahead.clamp(0, 64);
    cfg.ATH_offset_db = 0.0 - gfp.ATH_lower_db;
    cfg.ATH_offset_factor = 10.0f32.powf(cfg.ATH_offset_db * 0.1f32);
    cfg.ATHcurve = gfp.ATHcurve;
    cfg.ATHtype = gfp.ATHtype;
    cfg.ATHonly = gfp.ATHonly;
    cfg.ATHshort = gfp.ATHshort;
    cfg.noATH = gfp.noATH;

    cfg.quant_comp = gfp.quant_comp;
    cfg.quant_comp_short = gfp.quant_comp_short;

    cfg.use_temporal_masking_effect = gfp.useTemporal;
    if cfg.mode == MpegMode::JOINT_STEREO {
        cfg.use_safe_joint_stereo = gfp.exp_nspsytune & 2;
    } else {
        cfg.use_safe_joint_stereo = 0;
    }
    cfg.adjust_bass_db = nspsytune_db(gfp.exp_nspsytune, 2);
    cfg.adjust_alto_db = nspsytune_db(gfp.exp_nspsytune, 8);
    cfg.adjust_treble_db = nspsytune_db(gfp.exp_nspsytune, 14);
    /*  to be compatible with Naoki's original code, the next 6 bits
    define only the amount of changing treble for sfb21 */
    cfg.adjust_sfb21_db = nspsytune_db(gfp.exp_nspsytune, 20) + cfg.adjust_treble_db;

    /* Setting up the PCM input data transform matrix, to apply
     * user defined re-scaling, and or two-to-one channel downmix.
     */
    {
        let mut m: [[FLOAT; 2]; 2] = [[1.0f32, 0.0f32], [0.0f32, 1.0f32]];

        /* user selected scaling of the samples */
        m[0][0] *= gfp.scale;
        m[0][1] *= gfp.scale;
        m[1][0] *= gfp.scale;
        m[1][1] *= gfp.scale;
        /* user selected scaling of the channel 0 (left) samples */
        m[0][0] *= gfp.scale_left;
        m[0][1] *= gfp.scale_left;
        /* user selected scaling of the channel 1 (right) samples */
        m[1][0] *= gfp.scale_right;
        m[1][1] *= gfp.scale_right;
        /* Downsample to Mono if 2 channels in and 1 channel out */
        if cfg.channels_in == 2 && cfg.channels_out == 1 {
            m[0][0] = 0.5f32 * (m[0][0] + m[1][0]);
            m[0][1] = 0.5f32 * (m[0][1] + m[1][1]);
            m[1][0] = 0.0;
            m[1][1] = 0.0;
        }
        cfg.pcm_transform[0][0] = m[0][0];
        cfg.pcm_transform[0][1] = m[0][1];
        cfg.pcm_transform[1][0] = m[1][0];
        cfg.pcm_transform[1][1] = m[1][1];
    }

    /* padding method as described in
     * "MPEG-Layer3 / Bitstream Syntax and Decoding"
     * by Martin Sieler, Ralph Sperschneider
     *
     * note: there is no padding for the very first frame
     *
     * Robert Hegemann 2000-06-22
     */
    gfc!().sv_enc.slot_lag = 0;
    gfc!().sv_enc.frac_SpF = 0;
    if cfg.vbr == VbrMode::vbr_off {
        let slot_lag = (((cfg.version + 1) as i64 * 72000 * cfg.avg_bitrate as i64)
            % cfg.samplerate_out as i64) as i32;
        gfc!().sv_enc.slot_lag = slot_lag;
        gfc!().sv_enc.frac_SpF = slot_lag;
    }

    gfc!().cfg = cfg;
    let _ = with_internal!(lame_init_bitstream(gfp));
    cfg = gfc!().cfg;

    iteration_init(gfc!());
    gfc!().cfg = cfg;
    if with_internal!(psymodel_init(gfp)) != 0 {
        return -1;
    }
    cfg = gfc!().cfg;

    cfg.buffer_constraint = get_max_frame_buffer_size_by_constraint(&cfg, gfp.strict_ISO);

    cfg.findReplayGain = gfp.findReplayGain;
    cfg.decode_on_the_fly = gfp.decode_on_the_fly;

    if cfg.decode_on_the_fly != 0 {
        cfg.findPeakSample = 1;
    }

    if cfg.findReplayGain != 0 {
        if let Some(rgdata) = gfc!().sv_rpg.rgdata.as_deref_mut() {
            let _ = init_gain_analysis(rgdata, cfg.samplerate_out as i64);
        }
    }

    /* HAVE_MPG123 decode-on-the-fly decoder setup: excluded from
    this port (PORTING.md); the reference build has no mpg123. */

    gfc!().cfg = cfg;
    /* updating lame internal flags finished successful */
    gfc!().lame_init_params_successful = 1;
    0
}

/// C `%g` formatting (6 significant digits, trailing zeros
/// trimmed) for the config reports.
fn fmt_g(x: f64) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    if !x.is_finite() {
        return format!("{x}");
    }
    let exp = x.abs().log10().floor() as i32;
    if (-4..6).contains(&exp) {
        let decimals = (5 - exp).max(0) as usize;
        let s = format!("{x:.decimals$}");
        trim_g_zeros(&s)
    } else {
        let s = format!("{x:.5e}");
        let (mantissa, exponent) = match s.split_once('e') {
            Some((m, e)) => (trim_g_zeros(m), e),
            None => (s.clone(), "0"),
        };
        let exp_val: i32 = exponent.parse().unwrap_or(0);
        format!("{mantissa}e{exp_val:+03}")
    }
}

fn trim_g_zeros(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}

/// Port of `lame_print_config()` (lame.c:1583): report the settled
/// encoding parameters through the message function.
pub fn lame_print_config(gfp: &LameGlobalFlags) {
    if is_lame_global_flags_valid(Some(gfp)) == 0 || gfp.internal_flags.is_none() {
        return;
    }
    let gfc = match gfp.internal_flags.as_deref() {
        Some(gfc) => gfc,
        None => return,
    };
    let cfg = &gfc.cfg;
    let out_samplerate = cfg.samplerate_out as f64;
    let in_samplerate = cfg.samplerate_in as f64;

    lame_msgf(
        Some(gfc),
        &format!(
            "LAME {} {} ({})\n",
            get_lame_version(),
            get_lame_os_bitness(),
            get_lame_url()
        ),
    );

    {
        let mut text = [0u8; 256];
        let mut disp = [0u8; VECTOR_IMPL_NAME_MAX];

        /* What could be selected here, rather than what the processor
        happens to carry. Not asked at all when the caller asked for
        none (lame.c:1608). */
        if gfp.vector_routines_request != VectorImpl::VECTOR_IMPL_NONE as i32 {
            let available = vector_impl_available_list(&mut text).to_string();
            if !available.is_empty() {
                lame_msgf(Some(gfc), &format!("CPU features: {available}\n"));
            }
        }

        /* Always printed, "NONE" included. */
        let display = vector_impl_display(
            Some(vector_impl_name(vector_implementation(gfc))),
            &mut disp,
        )
        .to_string();
        lame_msgf(Some(gfc), &format!("vector routines: {display}\n"));
    }

    if cfg.channels_in == 2 && cfg.channels_out == 1 {
        /* mono */
        lame_msgf(
            Some(gfc),
            "Autoconverting from stereo to mono. Setting encoding to mono mode.\n",
        );
    }

    if isResamplingNecessary(cfg) != 0 {
        lame_msgf(
            Some(gfc),
            &format!(
                "Resampling:  input {} kHz  output {} kHz\n",
                fmt_g(1.0e-3 * in_samplerate),
                fmt_g(1.0e-3 * out_samplerate)
            ),
        );
    }

    if cfg.highpass2 > 0.0 {
        lame_msgf(
            Some(gfc),
            &format!(
                "Using polyphase highpass filter, transition band: {:5.0} Hz - {:5.0} Hz\n",
                0.5 * cfg.highpass1 as f64 * out_samplerate,
                0.5 * cfg.highpass2 as f64 * out_samplerate
            ),
        );
    }
    if 0.0 < cfg.lowpass1 || 0.0 < cfg.lowpass2 {
        lame_msgf(
            Some(gfc),
            &format!(
                "Using polyphase lowpass filter, transition band: {:5.0} Hz - {:5.0} Hz\n",
                0.5 * cfg.lowpass1 as f64 * out_samplerate,
                0.5 * cfg.lowpass2 as f64 * out_samplerate
            ),
        );
    } else {
        lame_msgf(Some(gfc), "polyphase lowpass filter disabled\n");
    }

    if cfg.free_format != 0 {
        lame_msgf(
            Some(gfc),
            "Warning: many decoders cannot handle free format bitstreams\n",
        );
        if cfg.avg_bitrate > 320 {
            lame_msgf(
                Some(gfc),
                "Warning: many decoders cannot handle free format bitrates >320 kbps (see documentation)\n",
            );
        }
    }
}

/// Port of `huffman_search_name()` (lame.c:1661).
fn huffman_search_name(use_best_huffman: i32) -> &'static str {
    match use_best_huffman {
        1 => "best (outside loop)",
        2 => "best (inside loop, slow)",
        _ => "normal",
    }
}

/// Port of `mpeg_version_name()` (lame.c:1678).
fn mpeg_version_name(cfg: &SessionConfig) -> &'static str {
    if cfg.version == 1 {
        return "1";
    }
    if cfg.samplerate_out < 16000 {
        return "2.5";
    }
    "2"
}

/// Port of `channel_mode_name()` (lame.c:1692).
fn channel_mode_name(mode: MpegMode) -> &'static str {
    match mode {
        MpegMode::JOINT_STEREO => "joint stereo",
        MpegMode::STEREO => "stereo",
        MpegMode::DUAL_CHANNEL => "dual channel",
        MpegMode::MONO => "mono",
        MpegMode::NOT_SET => "not set (error)",
        _ => "unknown (error)",
    }
}

/// Port of `bitrate_mode_name()` (lame.c:1711); `None` is C NULL.
fn bitrate_mode_name(vbr: VbrMode) -> Option<&'static str> {
    match vbr {
        VbrMode::vbr_off => Some("constant bitrate - CBR"),
        VbrMode::vbr_abr => Some("variable bitrate - ABR"),
        VbrMode::vbr_rh => Some("variable bitrate - VBR rh"),
        VbrMode::vbr_mt => Some("variable bitrate - VBR mt"),
        VbrMode::vbr_mtrh => Some("variable bitrate - VBR mtrh"),
        _ => None,
    }
}

/// Port of `short_blocks_name()` (lame.c:1730).
fn short_blocks_name(short_blocks: ShortBlock) -> &'static str {
    match short_blocks {
        ShortBlock::short_block_allowed => "allowed",
        ShortBlock::short_block_coupled => "channel coupled",
        ShortBlock::short_block_dispensed => "dispensed",
        ShortBlock::short_block_forced => "forced",
        _ => "?",
    }
}

/// Port of `ath_use_name()` (lame.c:1749).
fn ath_use_name(cfg: &SessionConfig) -> &'static str {
    if cfg.noATH != 0 {
        return "not used";
    }
    if cfg.ATHonly != 0 {
        return "the only masking";
    }
    if cfg.ATHshort != 0 {
        return "the only masking for short blocks";
    }
    "using"
}

/// Port of `print_internals_misc()` (lame.c:1766).
fn print_internals_misc(gfp: &LameGlobalFlags, gfc: &LameInternalFlags) {
    lame_msgf(Some(gfc), "\nmisc:\n\n");
    lame_msgf(
        Some(gfc),
        &format!("\tscaling: {}\n", fmt_g(gfp.scale as f64)),
    );
    lame_msgf(
        Some(gfc),
        &format!("\tch0 (left) scaling: {}\n", fmt_g(gfp.scale_left as f64)),
    );
    lame_msgf(
        Some(gfc),
        &format!("\tch1 (right) scaling: {}\n", fmt_g(gfp.scale_right as f64)),
    );
    lame_msgf(
        Some(gfc),
        &format!(
            "\thuffman search: {}\n",
            huffman_search_name(gfc.cfg.use_best_huffman)
        ),
    );
    lame_msgf(
        Some(gfc),
        &format!("\texperimental Y={}\n", gfp.experimentalY),
    );
    lame_msgf(Some(gfc), "\t...\n");
}

/// Port of `print_internals_stream_format()` (lame.c:1783).
fn print_internals_stream_format(gfc: &LameInternalFlags) {
    let cfg = &gfc.cfg;
    let mode = bitrate_mode_name(cfg.vbr);
    let mut note = "";

    lame_msgf(Some(gfc), "\nstream format:\n\n");
    lame_msgf(
        Some(gfc),
        &format!("\tMPEG-{} Layer 3\n", mpeg_version_name(cfg)),
    );
    lame_msgf(
        Some(gfc),
        &format!(
            "\t{} channel - {}\n",
            cfg.channels_out,
            channel_mode_name(cfg.mode)
        ),
    );
    lame_msgf(
        Some(gfc),
        &format!(
            "\tpadding: {}\n",
            if cfg.vbr == VbrMode::vbr_off {
                "off"
            } else {
                "all"
            }
        ),
    );
    if crate::api::vbr_default == cfg.vbr {
        note = "(default)";
    } else if cfg.free_format != 0 {
        note = "(free format)";
    }
    match mode {
        Some(mode) => {
            lame_msgf(Some(gfc), &format!("\t{mode} {note}\n"));
        }
        None => {
            lame_msgf(Some(gfc), "\t ?? oops, some new one ?? \n");
        }
    }
    if cfg.write_lame_tag != 0 {
        lame_msgf(Some(gfc), "\tusing LAME Tag\n");
    }
    lame_msgf(Some(gfc), "\t...\n");
}

/// Port of `print_internals_psychoacoustic()` (lame.c:1814).
fn print_internals_psychoacoustic(gfc: &LameInternalFlags) {
    let cfg = &gfc.cfg;

    lame_msgf(Some(gfc), "\npsychoacoustic:\n\n");
    lame_msgf(
        Some(gfc),
        &format!(
            "\tusing short blocks: {}\n",
            short_blocks_name(cfg.short_blocks)
        ),
    );
    lame_msgf(
        Some(gfc),
        &format!("\tsubblock gain: {}\n", cfg.subblock_gain),
    );
    lame_msgf(
        Some(gfc),
        &format!(
            "\tadjust masking: {} dB\n",
            fmt_g(gfc.sv_qnt.mask_adjust as f64)
        ),
    );
    lame_msgf(
        Some(gfc),
        &format!(
            "\tadjust masking short: {} dB\n",
            fmt_g(gfc.sv_qnt.mask_adjust_short as f64)
        ),
    );
    lame_msgf(
        Some(gfc),
        &format!("\tquantization comparison: {}\n", cfg.quant_comp),
    );
    lame_msgf(
        Some(gfc),
        &format!("\t ^ comparison short blocks: {}\n", cfg.quant_comp_short),
    );
    lame_msgf(
        Some(gfc),
        &format!("\tnoise shaping: {}\n", cfg.noise_shaping),
    );
    lame_msgf(
        Some(gfc),
        &format!("\t ^ amplification: {}\n", cfg.noise_shaping_amp),
    );
    lame_msgf(
        Some(gfc),
        &format!("\t ^ stopping: {}\n", cfg.noise_shaping_stop),
    );
    lame_msgf(Some(gfc), &format!("\tATH: {}\n", ath_use_name(cfg)));
    lame_msgf(Some(gfc), &format!("\t ^ type: {}\n", cfg.ATHtype));
    lame_msgf(
        Some(gfc),
        &format!(
            "\t ^ shape: {} (only for type 4)\n",
            fmt_g(cfg.ATHcurve as f64)
        ),
    );
    lame_msgf(
        Some(gfc),
        &format!(
            "\t ^ level adjustement: {} dB\n",
            fmt_g(cfg.ATH_offset_db as f64)
        ),
    );
    let (use_adjust, aa_sensitivity_p) = match gfc.ATH.as_deref() {
        Some(ath) => (ath.use_adjust, ath.aa_sensitivity_p),
        None => (0, 0.0),
    };
    lame_msgf(Some(gfc), &format!("\t ^ adjust type: {use_adjust}\n"));
    lame_msgf(
        Some(gfc),
        &format!("\t ^ adjust sensitivity power: {aa_sensitivity_p:.6}\n"),
    );

    lame_msgf(Some(gfc), "\texperimental psy tunings by Naoki Shibata\n");
    lame_msgf(
        Some(gfc),
        &format!(
            "\t   adjust masking bass={} dB, alto={} dB, treble={} dB, sfb21={} dB\n",
            fmt_g(10.0 * (gfc.sv_qnt.longfact[0] as f64).log10()),
            fmt_g(10.0 * (gfc.sv_qnt.longfact[7] as f64).log10()),
            fmt_g(10.0 * (gfc.sv_qnt.longfact[14] as f64).log10()),
            fmt_g(10.0 * (gfc.sv_qnt.longfact[21] as f64).log10())
        ),
    );

    lame_msgf(
        Some(gfc),
        &format!(
            "\tusing temporal masking effect: {}\n",
            if cfg.use_temporal_masking_effect != 0 {
                "yes"
            } else {
                "no"
            }
        ),
    );
    lame_msgf(
        Some(gfc),
        &format!(
            "\tinterchannel masking ratio: {}\n",
            fmt_g(cfg.interChRatio as f64)
        ),
    );
    lame_msgf(Some(gfc), "\t...\n");
}

/// Port of `lame_print_internals()` (lame.c:1870): report the full
/// internal encoder configuration through the message function.
pub fn lame_print_internals(gfp: &LameGlobalFlags) {
    if is_lame_global_flags_valid(Some(gfp)) == 0 || gfp.internal_flags.is_none() {
        return;
    }
    let gfc = match gfp.internal_flags.as_deref() {
        Some(gfc) => gfc,
        None => return,
    };
    print_internals_misc(gfp, gfc);
    print_internals_stream_format(gfc);
    print_internals_psychoacoustic(gfc);
    lame_msgf(Some(gfc), "\n");
}

/// Port of `save_gain_values()` (lame.c:1888): ReplayGain and
/// no-clip scale from the finished encode.
fn save_gain_values(gfc: &mut LameInternalFlags) {
    let cfg = gfc.cfg;
    /* save the ReplayGain value */
    if cfg.findReplayGain != 0 {
        let radio_gain: FLOAT = match gfc.sv_rpg.rgdata.as_deref_mut() {
            Some(rgdata) => get_title_gain(rgdata),
            None => GAIN_NOT_ENOUGH_SAMPLES as FLOAT,
        };
        if crate::types::neq(radio_gain as f64, GAIN_NOT_ENOUGH_SAMPLES as f64) {
            gfc.ov_rpg.RadioGain = (radio_gain as f64 * 10.0 + 0.5).floor() as i32;
            /* round to nearest */
        } else {
            gfc.ov_rpg.RadioGain = 0;
        }
    }

    /* find the gain and scale change required for no clipping */
    if cfg.findPeakSample != 0 {
        if gfc.ov_rpg.PeakSample > 0.0 {
            gfc.ov_rpg.noclipGainChange =
                ((gfc.ov_rpg.PeakSample as f64 / 32767.0).log10() * 20.0 * 10.0).ceil() as i32;
            /* round up */

            if gfc.ov_rpg.noclipGainChange > 0 {
                /* clipping occurs */
                gfc.ov_rpg.noclipScale =
                    ((32767.0f32 / gfc.ov_rpg.PeakSample) * 100.0f32).floor() / 100.0f32;
                /* round down */
            } else {
                /* no clipping */
                gfc.ov_rpg.noclipScale = -1.0f32;
            }
        } else {
            /* Material with no non-zero sample cannot clip. */
            gfc.ov_rpg.noclipGainChange = 0;
            gfc.ov_rpg.noclipScale = -1.0f32;
        }
    }
}

/// Port of `update_inbuffer_size()` (lame.c:1931): grow the PCM
/// staging buffers to `nsamples`. The C allocation-failure return
/// (-2) has no counterpart; `Vec` allocation aborts instead.
fn update_inbuffer_size(gfc: &mut LameInternalFlags, nsamples: i32) -> i32 {
    let esv = &mut gfc.sv_enc;
    if esv.in_buffer_0.is_empty() || esv.in_buffer_nsamples < nsamples {
        esv.in_buffer_0 = vec![0.0; nsamples as usize];
        esv.in_buffer_1 = vec![0.0; nsamples as usize];
        esv.in_buffer_nsamples = nsamples;
    }
    0
}

/// Port of `calcNeeded()` (lame.c:1960): samples that must be in
/// `mfbuf` before a frame can be encoded.
#[allow(non_snake_case)]
fn calcNeeded(cfg: &SessionConfig) -> i32 {
    let pcm_samples_per_frame = SAMPLES_PER_GRANULE as i32 * cfg.mode_gr;

    let mut mf_needed = BLKSIZE as i32 + pcm_samples_per_frame - FFTOFFSET;
    /* amount needed for FFT */
    mf_needed = Max(mf_needed, 512 + pcm_samples_per_frame - 32);

    debug_assert!(MFSIZE as i32 >= mf_needed);

    mf_needed
}

/// Writable prefix of `mp3buf` for a C `mp3buf_size`: 0 means
/// unchecked (the whole slice), a positive size caps it, a
/// negative size blocks writing (empty slice).
fn effective_mp3buf_len(mp3buf_len: usize, mp3buf_size: i32) -> usize {
    if mp3buf_size == 0 {
        mp3buf_len
    } else if mp3buf_size > 0 {
        Min(mp3buf_len, mp3buf_size as usize)
    } else {
        0
    }
}

/// Port of `lame_encode_buffer_sample_t()` (lame.c:2004): the main
/// encoding interface over the staged `in_buffer` samples. Returns
/// bytes written to `mp3buf`, or a negative error code. The C
/// `mfbuf` pointers are `sv_enc.mfbuf[ch][mf_start..]`, which
/// `fill_buffer` and `lame_encode_mp3_frame` address through `gfc`.
fn lame_encode_buffer_sample_t(
    gfc: &mut LameInternalFlags,
    mut nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    let cfg = gfc.cfg;
    let pcm_samples_per_frame = SAMPLES_PER_GRANULE as i32 * cfg.mode_gr;
    let mut mp3size: i32 = 0;
    let cap = effective_mp3buf_len(mp3buf.len(), mp3buf_size);
    let out = &mut mp3buf[..cap];

    if gfc.class_id != LAME_ID as u64 {
        return -3;
    }

    if nsamples == 0 {
        return 0;
    }

    /* copy out any tags that may have been written into bitstream */
    let mp3out = copy_buffer(gfc, out, 0);
    if mp3out < 0 {
        return mp3out; /* not enough buffer space */
    }
    if mp3out > 0 {
        mp3size += mp3out;
    }

    /* The staging buffers are held outside `gfc` while encoding so
    `fill_buffer` can read them while mutating the encoder state;
    C aliases them through pointers. */
    let in_buffer_0 = std::mem::take(&mut gfc.sv_enc.in_buffer_0);
    let in_buffer_1 = std::mem::take(&mut gfc.sv_enc.in_buffer_1);
    let mut in_offset: i32 = 0;

    let mf_needed = calcNeeded(&cfg);

    /* Bounded loop: every iteration consumes input or encodes a
    frame; the cap only fires where C would spin forever. */
    let mut iterations_left: i64 = nsamples as i64 * 4 + 1_000_000;
    let mut result: Option<i32> = None;
    while nsamples > 0 {
        iterations_left -= 1;
        if iterations_left < 0 {
            result = Some(-2);
            break;
        }
        let mut n_in: i32 = 0; /* number of input samples processed with fill_buffer */
        let mut n_out: i32 = 0; /* number of samples output with fill_buffer */
        /* n_in <> n_out if we are resampling */

        /* move the samples in use to the start of mfbuf only when the next
        frame of input would not fit behind them */
        if gfc.sv_enc.mf_size < mf_needed
            && gfc.sv_enc.mf_start + gfc.sv_enc.mf_size + pcm_samples_per_frame > MFBUF_SIZE as i32
        {
            for ch in 0..cfg.channels_out as usize {
                let mf_start = gfc.sv_enc.mf_start as usize;
                let mf_size = gfc.sv_enc.mf_size as usize;
                gfc.sv_enc.mfbuf[ch].copy_within(mf_start..mf_start + mf_size, 0);
            }
            gfc.sv_enc.mf_start = 0;
        }

        /* copy in new samples into mfbuf, with resampling - unless a frame
        is still waiting there from a call whose output did not fit; it
        is encoded first */
        if gfc.sv_enc.mf_size < mf_needed {
            let in_buffer: [&[sample_t]; 2] = [
                &in_buffer_0[in_offset as usize..],
                &in_buffer_1[in_offset as usize..],
            ];
            if fill_buffer(gfc, in_buffer, nsamples, &mut n_in, &mut n_out) < 0 {
                result = Some(-2);
                break;
            }
        }

        /* compute ReplayGain of resampled input if requested */
        if cfg.findReplayGain != 0 && cfg.decode_on_the_fly == 0 {
            let mf_size = gfc.sv_enc.mf_size as usize;
            let mf_start = gfc.sv_enc.mf_start as usize;
            let left: Vec<sample_t> = gfc.sv_enc.mfbuf[0]
                [mf_start + mf_size..mf_start + mf_size + n_out as usize]
                .to_vec();
            let right: Vec<sample_t> = gfc.sv_enc.mfbuf[1]
                [mf_start + mf_size..mf_start + mf_size + n_out as usize]
                .to_vec();
            let analyzed = match gfc.sv_rpg.rgdata.as_deref_mut() {
                Some(rgdata) => analyze_samples(
                    rgdata,
                    &left,
                    if cfg.channels_out == 2 {
                        Some(&right[..])
                    } else {
                        None
                    },
                    n_out as usize,
                    cfg.channels_out,
                ),
                None => GAIN_ANALYSIS_ERROR,
            };
            if analyzed == GAIN_ANALYSIS_ERROR {
                result = Some(-6);
                break;
            }
        }

        /* update in_buffer counters */
        nsamples -= n_in;
        in_offset += n_in;

        /* update mfbuf[] counters */
        gfc.sv_enc.mf_size += n_out;
        debug_assert!(gfc.sv_enc.mf_size <= MFSIZE as i32);
        debug_assert!(gfc.sv_enc.mf_start + gfc.sv_enc.mf_size <= MFBUF_SIZE as i32);

        /* lame_encode_flush may have set mf_samples_to_encode to 0
         * so we have to reinitialize it here when that happened.
         */
        if gfc.sv_enc.mf_samples_to_encode < 1 {
            gfc.sv_enc.mf_samples_to_encode = ENCDELAY + POSTDELAY;
        }
        gfc.sv_enc.mf_samples_to_encode += n_out;

        if gfc.sv_enc.mf_size >= mf_needed {
            /* encode the frame. C passes mfbuf[ch] + mf_start pointers
            aliasing gfc; the windows are copied so the encoder can
            hold &mut gfc while reading them. */
            let mf_start = gfc.sv_enc.mf_start as usize;
            let mf_size = gfc.sv_enc.mf_size as usize;
            let inbuf_l: Vec<sample_t> = gfc.sv_enc.mfbuf[0][mf_start..mf_start + mf_size].to_vec();
            let inbuf_r: Vec<sample_t> = gfc.sv_enc.mfbuf[1][mf_start..mf_start + mf_size].to_vec();
            let ret = crate::encoder::lame_encode_mp3_frame(
                gfc,
                &inbuf_l,
                &inbuf_r,
                &mut out[mp3size as usize..],
            );
            if ret < 0 {
                result = Some(ret);
                break;
            }
            if ret > 0 {
                mp3size += ret;
            }

            /* the next frame starts one frame later */
            gfc.sv_enc.mf_start += pcm_samples_per_frame;
            gfc.sv_enc.mf_size -= pcm_samples_per_frame;
            gfc.sv_enc.mf_samples_to_encode -= pcm_samples_per_frame;
        }
    }

    gfc.sv_enc.in_buffer_0 = in_buffer_0;
    gfc.sv_enc.in_buffer_1 = in_buffer_1;

    match result {
        Some(ret) => ret,
        None => {
            debug_assert!(nsamples == 0);
            mp3size
        }
    }
}

/// Port of `enum PCMSampleType` (lame.c:2115).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PcmSampleType {
    pcm_short_type,
    pcm_int_type,
    pcm_long_type,
    pcm_float_type,
    pcm_double_type,
}

/// Port of `struct pcm_layout` (lame.c:2124): how the samples of
/// one encode entry point are laid out.
#[derive(Debug, Clone, Copy)]
struct PcmLayout {
    sample_type: PcmSampleType,
    /// 1 for two arrays, 2 for one interleaved array.
    stride: i32,
    /// The factor that scales a sample to 16-bit full scale.
    to_16bit: FLOAT,
}

/// Port of `INT_TO_16BIT` (lame.c:2131).
const INT_TO_16BIT: FLOAT = 1.0 / (1i64 << (8 * 4 - 16)) as FLOAT;
/// Port of `LONG_TO_16BIT` (lame.c:2133); `long` is 64-bit in the
/// reference build.
const LONG_TO_16BIT: FLOAT = 1.0 / (1i64 << (8 * 8 - 16)) as FLOAT;

const LAYOUT_SHORT: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_short_type,
    stride: 1,
    to_16bit: 1.0,
};
const LAYOUT_SHORT_INTERLEAVED: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_short_type,
    stride: 2,
    to_16bit: 1.0,
};
const LAYOUT_INT: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_int_type,
    stride: 1,
    to_16bit: INT_TO_16BIT,
};
const LAYOUT_INT_INTERLEAVED: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_int_type,
    stride: 2,
    to_16bit: INT_TO_16BIT,
};
const LAYOUT_LONG: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_long_type,
    stride: 1,
    to_16bit: 1.0,
};
const LAYOUT_LONG_FULL: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_long_type,
    stride: 1,
    to_16bit: LONG_TO_16BIT,
};
const LAYOUT_FLOAT: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_float_type,
    stride: 1,
    to_16bit: 1.0,
};
const LAYOUT_IEEE_FLOAT: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_float_type,
    stride: 1,
    to_16bit: 32767.0,
};
const LAYOUT_IEEE_FLOAT_INTERLEAVED: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_float_type,
    stride: 2,
    to_16bit: 32767.0,
};
const LAYOUT_IEEE_DOUBLE: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_double_type,
    stride: 1,
    to_16bit: 32767.0,
};
const LAYOUT_IEEE_DOUBLE_INTERLEAVED: PcmLayout = PcmLayout {
    sample_type: PcmSampleType::pcm_double_type,
    stride: 2,
    to_16bit: 32767.0,
};

/// Port of the `COPY_AND_TRANSFORM`/`COPY_INTEGER` macros inside
/// `lame_copy_inbuffer()` (lame.c:2191): validate, transform by
/// the PCM matrix `m` and stage into `in_buffer_0/1`. `validate`
/// screens non-finite float samples; `bound_check` refuses scaled
/// samples beyond the loudest input. Returns 0 or -1.
#[allow(clippy::too_many_arguments)]
fn copy_and_transform<T: Copy>(
    gfc: &mut LameInternalFlags,
    l: &[T],
    r: &[T],
    nsamples: i32,
    stride: i32,
    m: [[FLOAT; 2]; 2],
    bound_check: bool,
    to_sample: impl Fn(T) -> sample_t,
    validate: impl Fn(T, T) -> bool,
) -> i32 {
    let loudest = MAX_INPUT_SCALE * 32768.0f32;
    /* C reads past the caller's buffer for a short one; refuse. */
    let needed = if nsamples > 0 {
        (nsamples as usize - 1) * stride as usize + 1
    } else {
        0
    };
    if l.len() < needed || r.len() < needed {
        return -1;
    }
    let esv = &mut gfc.sv_enc;
    let mut i = 0;
    while i < nsamples {
        let bl = l[(i * stride) as usize];
        let br = r[(i * stride) as usize];
        if !validate(bl, br) {
            return -1;
        }
        let xl: sample_t = to_sample(bl);
        let xr: sample_t = to_sample(br);
        let u: sample_t = xl * m[0][0] + xr * m[0][1];
        let v: sample_t = xl * m[1][0] + xr * m[1][1];
        if bound_check && (u > loudest || u < -loudest || v > loudest || v < -loudest) {
            return -1;
        }
        esv.in_buffer_0[i as usize] = u;
        esv.in_buffer_1[i as usize] = v;
        i += 1;
    }
    0
}

#[allow(clippy::too_many_arguments)]
/// Port of `lame_copy_inbuffer()` (lame.c:2148): copy the caller's
/// PCM into the staging buffers as `sample_t`, applying the PCM
/// transform and the input validation. The C `void *` buffers
/// become typed slices per entry point (see the `lame_encode_*`
/// wrappers); this dispatch keeps the C layout table.
fn lame_copy_inbuffer<T: Copy>(
    gfc: &mut LameInternalFlags,
    l: &[T],
    r: &[T],
    nsamples: i32,
    layout: &PcmLayout,
    to_sample: impl Fn(T) -> sample_t + Copy,
    validate: impl Fn(T, T) -> bool + Copy,
    full_range: Option<f64>,
) -> i32 {
    let stride = layout.stride;
    let s = layout.to_16bit;
    let cfg = gfc.cfg;
    let loudest = MAX_INPUT_SCALE * 32768.0f32;

    /* Apply user defined re-scaling */
    let mut m: [[FLOAT; 2]; 2] = [[0.0; 2]; 2];
    m[0][0] = s * cfg.pcm_transform[0][0];
    m[0][1] = s * cfg.pcm_transform[0][1];
    m[1][0] = s * cfg.pcm_transform[1][0];
    m[1][1] = s * cfg.pcm_transform[1][1];
    let gain_l = (m[0][0] as f64).abs() + (m[0][1] as f64).abs();
    let gain_r = (m[1][0] as f64).abs() + (m[1][1] as f64).abs();
    let gain = if gain_l > gain_r { gain_l } else { gain_r };

    /* Integer sample types cannot represent NaN or infinity; only the
    floating point ones are screened for them. Every type is refused
    beyond the loudest input the encoder takes, once scaled - checked
    per sample only where the type's full range times the scaling can
    get there. */
    let bound_check = match layout.sample_type {
        PcmSampleType::pcm_float_type | PcmSampleType::pcm_double_type => true,
        /* COPY_INTEGER: only where the full range can reach the bound */
        _ => match full_range {
            Some(full_range) => full_range * gain > loudest as f64,
            None => true,
        },
    };
    copy_and_transform(
        gfc,
        l,
        r,
        nsamples,
        stride,
        m,
        bound_check,
        to_sample,
        validate,
    )
}

/// Port of `lame_encode_buffer_template()` (lame.c:2246): shared
/// validation and staging for every PCM entry point. An empty
/// slice is the C NULL buffer.
#[allow(clippy::too_many_arguments)]
fn lame_encode_buffer_template<T: Copy>(
    gfp: &mut LameGlobalFlags,
    buffer_l: &[T],
    buffer_r: &[T],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
    layout: &PcmLayout,
    to_sample: impl Fn(T) -> sample_t + Copy,
    validate: impl Fn(T, T) -> bool + Copy,
    full_range: Option<f64>,
) -> i32 {
    if is_lame_global_flags_valid(Some(gfp)) == 0 {
        return -3;
    }
    let gfc = match gfp.internal_flags.as_deref_mut() {
        Some(gfc) => gfc,
        None => return -3,
    };
    if is_lame_internal_flags_valid(gfc) == 0 {
        return -3;
    }
    if nsamples == 0 {
        return 0;
    }
    if nsamples < 0 {
        return LameErrorcodes::LAME_BADINPUTDATA as i32;
    }
    if update_inbuffer_size(gfc, nsamples) != 0 {
        return -2;
    }

    /* make a copy of input buffer, changing type to sample_t */
    let rc = if gfc.cfg.channels_in > 1 {
        if buffer_l.is_empty() || buffer_r.is_empty() {
            return 0;
        }
        lame_copy_inbuffer(
            gfc, buffer_l, buffer_r, nsamples, layout, to_sample, validate, full_range,
        )
    } else {
        if buffer_l.is_empty() {
            return 0;
        }
        /* An interleaved entry point on a mono session would read one
        channel's worth of samples past the buffer's end. Reject the
        combination (lame.c:2276). */
        if layout.stride != 1 {
            return LameErrorcodes::LAME_BADINPUTDATA as i32;
        }
        lame_copy_inbuffer(
            gfc, buffer_l, buffer_l, nsamples, layout, to_sample, validate, full_range,
        )
    };
    /* A non-finite sample would spread through the psycho acoustic
     * model and turn the whole frame into noise; one beyond the
     * loudest input is more than any frame can carry.
     */
    if rc != 0 {
        return LameErrorcodes::LAME_BADINPUTDATA as i32;
    }

    lame_encode_buffer_sample_t(gfc, nsamples, mp3buf, mp3buf_size)
}

/// Port of `lame_encode_buffer()` (lame.c:2311): encode `short`
/// PCM, full scale +/-32768. `nsamples` is per channel; returns
/// bytes written to `mp3buf` or a negative error code.
pub fn lame_encode_buffer(
    gfp: &mut LameGlobalFlags,
    pcm_l: &[i16],
    pcm_r: &[i16],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    lame_encode_buffer_template(
        gfp,
        pcm_l,
        pcm_r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_SHORT,
        |x| x as sample_t,
        |_, _| true,
        Some(32768.0),
    )
}

/// Port of `lame_encode_buffer_float()` (lame.c:2320): encode
/// `float` PCM normalized to +/-32768 for full scale.
pub fn lame_encode_buffer_float(
    gfp: &mut LameGlobalFlags,
    pcm_l: &[f32],
    pcm_r: &[f32],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    lame_encode_buffer_template(
        gfp,
        pcm_l,
        pcm_r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_FLOAT,
        |x| x,
        |l, r| float_is_finite(l) && float_is_finite(r),
        None,
    )
}

/// Port of `lame_encode_buffer_ieee_float()` (lame.c:2329): encode
/// `float` PCM normalized to +/-1.0 for full scale.
pub fn lame_encode_buffer_ieee_float(
    gfp: &mut LameGlobalFlags,
    pcm_l: &[f32],
    pcm_r: &[f32],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    lame_encode_buffer_template(
        gfp,
        pcm_l,
        pcm_r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_IEEE_FLOAT,
        |x| x,
        |l, r| float_is_finite(l) && float_is_finite(r),
        None,
    )
}

/// Port of `lame_encode_buffer_interleaved_ieee_float()`
/// (lame.c:2338): interleaved `float` PCM, +/-1.0 full scale.
/// `nsamples` is per channel.
pub fn lame_encode_buffer_interleaved_ieee_float(
    gfp: &mut LameGlobalFlags,
    pcm: &[f32],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    let (l, r) = interleaved_views(pcm);
    lame_encode_buffer_template(
        gfp,
        l,
        r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_IEEE_FLOAT_INTERLEAVED,
        |x| x,
        |l, r| float_is_finite(l) && float_is_finite(r),
        None,
    )
}

/// Port of `lame_encode_buffer_ieee_double()` (lame.c:2347):
/// encode `double` PCM normalized to +/-1.0 for full scale.
pub fn lame_encode_buffer_ieee_double(
    gfp: &mut LameGlobalFlags,
    pcm_l: &[f64],
    pcm_r: &[f64],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    lame_encode_buffer_template(
        gfp,
        pcm_l,
        pcm_r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_IEEE_DOUBLE,
        |x| x as sample_t,
        |l, r| double_is_finite(l) && double_is_finite(r),
        None,
    )
}

/// Port of `lame_encode_buffer_interleaved_ieee_double()`
/// (lame.c:2356): interleaved `double` PCM, +/-1.0 full scale.
pub fn lame_encode_buffer_interleaved_ieee_double(
    gfp: &mut LameGlobalFlags,
    pcm: &[f64],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    let (l, r) = interleaved_views(pcm);
    lame_encode_buffer_template(
        gfp,
        l,
        r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_IEEE_DOUBLE_INTERLEAVED,
        |x| x as sample_t,
        |l, r| double_is_finite(l) && double_is_finite(r),
        None,
    )
}

/// Port of `lame_encode_buffer_int()` (lame.c:2382): encode `int`
/// PCM using the full range of the type.
pub fn lame_encode_buffer_int(
    gfp: &mut LameGlobalFlags,
    pcm_l: &[i32],
    pcm_r: &[i32],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    lame_encode_buffer_template(
        gfp,
        pcm_l,
        pcm_r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_INT,
        |x| x as sample_t,
        |_, _| true,
        Some(2147483648.0),
    )
}

/// Port of `lame_encode_buffer_long2()` (lame.c:2407): encode
/// `long` PCM using the full range of the type (64-bit here).
pub fn lame_encode_buffer_long2(
    gfp: &mut LameGlobalFlags,
    pcm_l: &[i64],
    pcm_r: &[i64],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    lame_encode_buffer_template(
        gfp,
        pcm_l,
        pcm_r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_LONG_FULL,
        |x| x as sample_t,
        |_, _| true,
        Some(i64::MAX as f64 + 1.0),
    )
}

/// Port of `lame_encode_buffer_long()` (lame.c:2432): encode
/// `long` PCM scaled as if it were `short` (+/-32768).
pub fn lame_encode_buffer_long(
    gfp: &mut LameGlobalFlags,
    pcm_l: &[i64],
    pcm_r: &[i64],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    lame_encode_buffer_template(
        gfp,
        pcm_l,
        pcm_r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_LONG,
        |x| x as sample_t,
        |_, _| true,
        Some(i64::MAX as f64 + 1.0),
    )
}

/// Port of `lame_encode_buffer_interleaved()` (lame.c:2460):
/// interleaved `short` PCM. On a mono session returns
/// `LAME_BADINPUTDATA`, as in C.
pub fn lame_encode_buffer_interleaved(
    gfp: &mut LameGlobalFlags,
    pcm: &[i16],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    let (l, r) = interleaved_views(pcm);
    lame_encode_buffer_template(
        gfp,
        l,
        r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_SHORT_INTERLEAVED,
        |x| x as sample_t,
        |_, _| true,
        Some(32768.0),
    )
}

/// Port of `lame_encode_buffer_interleaved_int()` (lame.c:2486):
/// interleaved `int` PCM, full range of the type.
pub fn lame_encode_buffer_interleaved_int(
    gfp: &mut LameGlobalFlags,
    pcm: &[i32],
    nsamples: i32,
    mp3buf: &mut [u8],
    mp3buf_size: i32,
) -> i32 {
    let (l, r) = interleaved_views(pcm);
    lame_encode_buffer_template(
        gfp,
        l,
        r,
        nsamples,
        mp3buf,
        mp3buf_size,
        &LAYOUT_INT_INTERLEAVED,
        |x| x as sample_t,
        |_, _| true,
        Some(2147483648.0),
    )
}

/// The C `pcm` / `pcm + 1` pair of an interleaved entry point.
fn interleaved_views<T>(pcm: &[T]) -> (&[T], &[T]) {
    if pcm.is_empty() {
        (pcm, pcm)
    } else {
        (pcm, &pcm[1..])
    }
}

/// Port of `lame_encode_flush_nogap()` (lame.c:2523): finish one
/// MP3 of a gapless series, keeping the encoder running. FLAME's
/// queued lookahead frames are not written here, as in C.
pub fn lame_encode_flush_nogap(
    gfp: &mut LameGlobalFlags,
    mp3buffer: &mut [u8],
    mp3buffer_size: i32,
) -> i32 {
    let mut rc = -3;
    if is_lame_global_flags_valid(Some(gfp)) != 0 {
        if let Some(gfc) = gfp.internal_flags.as_deref_mut() {
            if is_lame_internal_flags_valid(gfc) != 0 {
                flush_bitstream(gfc);
                /* if user specifed buffer size = 0, dont check size */
                let cap = effective_mp3buf_len(mp3buffer.len(), mp3buffer_size);
                rc = copy_buffer(gfc, &mut mp3buffer[..cap], 1);
                save_gain_values(gfc);
            }
        }
    }
    rc
}

/// ID3v2 writing is excluded from this port (PORTING.md). With no
/// tag fields set — the only state reachable without the excluded
/// `id3tag_*` setters — C `id3tag_write_v2()` writes nothing and
/// returns 0; a set tag spec is refused with -1 instead of being
/// silently dropped.
fn id3tag_write_v2(gfp: &mut LameGlobalFlags) -> i32 {
    match gfp.internal_flags.as_deref() {
        Some(gfc) if gfc.tag_spec.flags != 0 => -1,
        _ => 0,
    }
}

/// ID3v1 writing is excluded from this port (PORTING.md); see
/// `id3tag_write_v2`. C `id3tag_write_v1()` returns 0 when no tag
/// fields are set.
fn id3tag_write_v1(gfp: &mut LameGlobalFlags) -> i32 {
    match gfp.internal_flags.as_deref() {
        Some(gfc) if gfc.tag_spec.flags != 0 => -1,
        _ => 0,
    }
}

/// Port of `lame_init_bitstream()` (lame.c:2558): start a new
/// bitstream — leading tags, frame counter and histograms reset.
/// 0 on success, -3 if the instance is not usable.
pub fn lame_init_bitstream(gfp: &mut LameGlobalFlags) -> i32 {
    if is_lame_global_flags_valid(Some(gfp)) != 0 && gfp.internal_flags.is_some() {
        {
            let write_id3tag_automatic = gfp.write_id3tag_automatic;
            let write_lame_tag;
            {
                let gfc = match gfp.internal_flags.as_deref_mut() {
                    Some(gfc) => gfc,
                    None => return -3,
                };
                gfc.ov_enc.frame_number = 0;
                write_lame_tag = gfc.cfg.write_lame_tag;
            }

            if write_id3tag_automatic != 0 {
                let _ = id3tag_write_v2(gfp);
            }
            {
                let gfc = match gfp.internal_flags.as_deref_mut() {
                    Some(gfc) => gfc,
                    None => return -3,
                };
                /* initialize histogram data optionally used by frontend */
                gfc.ov_enc.bitrate_channelmode_hist = [[0; 5]; 16];
                gfc.ov_enc.bitrate_blocktype_hist = [[0; 6]; 16];

                gfc.ov_rpg.PeakSample = 0.0;
            }

            /* Write initial VBR Header to bitstream and init VBR data */
            if write_lame_tag != 0 {
                let _ = InitVbrTag(gfp);
            }

            return 0;
        }
    }
    -3
}

/// Port of `calc_mp3buffer_size_remaining()` (lame.c:2595).
fn calc_mp3buffer_size_remaining(mp3buffer_size: i32, mp3count: i32) -> i32 {
    /* if user specifed buffer size = 0, dont check size */
    if mp3buffer_size == 0 {
        i32::MAX
    } else if mp3buffer_size > 0 && mp3count >= 0 {
        let mp3buffer_size_remaining = mp3buffer_size - mp3count;
        if mp3buffer_size_remaining > 0 {
            return mp3buffer_size_remaining;
        }
        debug_assert!(mp3buffer_size_remaining >= 0);
        /* we reached the end of the output buffer, set to -1
          because we have to distinguish this case from the case above,
          where the caller did not specify any buffer size
        */
        -1
    } else {
        /* values are invalid, block writing into output buffer */
        -1
    }
}

/// Port of `lame_encode_flush()` (lame.c:2646): finish the stream,
/// encoding what is still buffered (plus the frames in FLAME's
/// lookahead queue) with zero padding. Returns bytes written or a
/// negative error code; -3 if the instance is not usable.
pub fn lame_encode_flush(
    gfp: &mut LameGlobalFlags,
    mp3buffer: &mut [u8],
    mp3buffer_size: i32,
) -> i32 {
    let buffer = [[0i16; 1152]; 2];
    let mut imp3: i32 = 0;
    let mut mp3count: i32 = 0;
    let mut mp3buffer_size_remaining: i32;

    if is_lame_global_flags_valid(Some(gfp)) == 0 {
        return -3;
    }
    let (cfg, mf_samples_to_encode) = match gfp.internal_flags.as_deref() {
        Some(gfc) => {
            if is_lame_internal_flags_valid(gfc) == 0 {
                return -3;
            }
            (gfc.cfg, gfc.sv_enc.mf_samples_to_encode)
        }
        None => return -3,
    };

    /* Was flush already called? */
    if mf_samples_to_encode < 1 {
        return 0;
    }
    let pcm_samples_per_frame = SAMPLES_PER_GRANULE as i32 * cfg.mode_gr;
    let mf_needed = calcNeeded(&cfg);

    let mut samples_to_encode = mf_samples_to_encode - POSTDELAY;

    let is_resampling_necessary = isResamplingNecessary(&cfg);
    let mut resample_ratio: f64 = 1.0;
    if is_resampling_necessary != 0 {
        resample_ratio = cfg.samplerate_in as f64 / cfg.samplerate_out as f64;
        /* delay due to resampling; needs to be fixed, if resampling code gets changed */
        samples_to_encode += (16.0 / resample_ratio) as i32;
    }
    let mut end_padding = pcm_samples_per_frame - (samples_to_encode % pcm_samples_per_frame);
    if end_padding < SAMPLES_PER_GRANULE as i32 {
        end_padding += pcm_samples_per_frame;
    }
    if let Some(gfc) = gfp.internal_flags.as_deref_mut() {
        gfc.ov_enc.encoder_padding = end_padding;
    }

    let mut frames_left = (samples_to_encode + end_padding) / pcm_samples_per_frame;
    /* FLAME lookahead: frames still waiting in the queue are pushed out by
    the same zero padding (the frames it produces are never written) */
    if let Some(gfc) = gfp.internal_flags.as_deref() {
        frames_left += flame_pending(gfc);
    }

    /* Bounded loop: each pass feeds at least one padding sample and
    frames_left only decreases; the cap fires only where C would
    spin forever. */
    let mut iterations_left: i64 = 1_000_000;
    while frames_left > 0 && imp3 >= 0 {
        iterations_left -= 1;
        if iterations_left < 0 {
            return LameErrorcodes::LAME_GENERICERROR as i32;
        }
        let (frame_num, mf_size) = match gfp.internal_flags.as_deref() {
            Some(gfc) => (gfc.ov_enc.frame_number, gfc.sv_enc.mf_size),
            None => return -3,
        };
        let mut bunch = mf_needed - mf_size;

        bunch = ((bunch as f64 * resample_ratio) as i32).clamp(1, 1152);

        mp3buffer_size_remaining = calc_mp3buffer_size_remaining(mp3buffer_size, mp3count);

        /* send in a frame of 0 padding until all internal sample buffers
         * are flushed
         */
        let cap = effective_mp3buf_len(
            mp3buffer.len() - mp3count as usize,
            mp3buffer_size_remaining,
        );
        imp3 = lame_encode_buffer(
            gfp,
            &buffer[0],
            &buffer[1],
            bunch,
            &mut mp3buffer[mp3count as usize..mp3count as usize + cap],
            mp3buffer_size_remaining,
        );
        if imp3 > 0 {
            mp3count += imp3;
        }
        {
            /* even a single pcm sample can produce several frames!
             * for example: 1 Hz input file resampled to 8 kHz mpeg2.5
             */
            let new_frame_number = match gfp.internal_flags.as_deref() {
                Some(gfc) => gfc.ov_enc.frame_number,
                None => return -3,
            };
            let new_frames = new_frame_number - frame_num;
            if new_frames > 0 {
                frames_left -= new_frames;
            }
        }
    }
    /* Set mf_samples_to_encode to 0, so we may detect
     * and break loops calling it more than once in a row.
     */
    if let Some(gfc) = gfp.internal_flags.as_deref_mut() {
        gfc.sv_enc.mf_samples_to_encode = 0;
    }

    if imp3 < 0 {
        /* some type of fatal error */
        return imp3;
    }

    mp3buffer_size_remaining = calc_mp3buffer_size_remaining(mp3buffer_size, mp3count);

    /* mp3 related stuff.  bit buffer might still contain some mp3 data */
    {
        let gfc = match gfp.internal_flags.as_deref_mut() {
            Some(gfc) => gfc,
            None => return -3,
        };
        flush_bitstream(gfc);
        let cap = effective_mp3buf_len(
            mp3buffer.len() - mp3count as usize,
            mp3buffer_size_remaining,
        );
        imp3 = copy_buffer(
            gfc,
            &mut mp3buffer[mp3count as usize..mp3count as usize + cap],
            1,
        );
        save_gain_values(gfc);
    }
    if imp3 < 0 {
        /* some type of fatal error */
        return imp3;
    }
    if imp3 > 0 {
        mp3count += imp3;
    }
    mp3buffer_size_remaining = mp3buffer_size - mp3count;
    /* if user specifed buffer size = 0, dont check size */
    if mp3buffer_size == 0 {
        mp3buffer_size_remaining = i32::MAX;
    }

    if gfp.write_id3tag_automatic != 0 {
        /* write a id3 tag to the bitstream */
        let _ = id3tag_write_v1(gfp);

        let gfc = match gfp.internal_flags.as_deref_mut() {
            Some(gfc) => gfc,
            None => return -3,
        };
        let cap = effective_mp3buf_len(
            mp3buffer.len() - mp3count as usize,
            mp3buffer_size_remaining,
        );
        imp3 = copy_buffer(
            gfc,
            &mut mp3buffer[mp3count as usize..mp3count as usize + cap],
            0,
        );

        if imp3 < 0 {
            return imp3;
        }
        mp3count += imp3;
    }
    mp3count
}

/// Port of `lame_close()` (lame.c:2767): release an encoder
/// instance and everything it allocated. Takes the owning slot;
/// `None` (C NULL) does nothing. 0 on success, -3 if the instance
/// had already lost its internal state.
pub fn lame_close(gfp: &mut LameT) -> i32 {
    let mut ret = 0;
    let valid = match gfp.as_deref() {
        Some(g) => g.class_id == LAME_ID,
        None => false,
    };
    if valid {
        if let Some(mut g) = gfp.take() {
            g.class_id = 0;
            match g.internal_flags.take() {
                None => {
                    ret = -3;
                }
                Some(mut gfc) => {
                    if gfc.class_id != LAME_ID as u64 {
                        ret = -3;
                    }
                    gfc.lame_init_params_successful = 0;
                    gfc.class_id = 0;
                    /* this routine will free all malloc'd data in gfc, and
                    then free gfc: */
                    freegfc(gfc);
                }
            }
            /* C frees the flags only if lame_allocated_gfp; the owning
            Box drops either way. */
            g.lame_allocated_gfp = 0;
        }
    }
    ret
}

/// Port of `lame_encode_finish()` (lame.c:2808): flush and release
/// in one call. Deprecated in C; kept for parity.
pub fn lame_encode_finish(gfp: &mut LameT, mp3buffer: &mut [u8], mp3buffer_size: i32) -> i32 {
    let ret = match gfp.as_deref_mut() {
        Some(g) => lame_encode_flush(g, mp3buffer, mp3buffer_size),
        None => -3,
    };

    let _ = lame_close(gfp);

    ret
}

/// Port of `lame_mp3_tags_fid()` (lame.c:2840): write the finished
/// LAME tag into an already written MP3 file. The C `FILE *`
/// becomes a generic `Read + Write + Seek`.
pub fn lame_mp3_tags_fid<F: Read + Write + Seek>(gfp: &LameGlobalFlags, fp_stream: &mut F) {
    if is_lame_global_flags_valid(Some(gfp)) == 0 {
        return;
    }
    let gfc = match gfp.internal_flags.as_deref() {
        Some(gfc) => gfc,
        None => return,
    };
    if is_lame_internal_flags_valid(gfc) == 0 {
        return;
    }
    if gfc.cfg.write_lame_tag == 0 {
        return;
    }
    /* Write Xing header again */
    if fp_stream.seek(SeekFrom::Start(0)).is_ok() {
        let rc = PutVbrTag(gfp, fp_stream);
        match rc {
            -1 => {
                lame_errorf(Some(gfc), "Error: could not update LAME tag.\n");
            }
            -2 => {
                lame_errorf(
                    Some(gfc),
                    "Error: could not update LAME tag, file not seekable.\n",
                );
            }
            -3 => {
                lame_errorf(
                    Some(gfc),
                    "Error: could not update LAME tag, file not readable.\n",
                );
            }
            _ => { /* OK */ }
        }
    }
}

/// Port of `lame_init_internal_flags()` (lame.c:2883): internal
/// state defaults and the ATH/ReplayGain allocations. The C
/// allocation-failure return (-2) has no counterpart.
fn lame_init_internal_flags(gfc: &mut LameInternalFlags) -> i32 {
    gfc.cfg.vbr_min_bitrate_index = 1; /* not  0 ????? */
    gfc.cfg.vbr_max_bitrate_index = 13; /* not 14 ????? */
    gfc.cfg.decode_on_the_fly = 0;
    gfc.cfg.findReplayGain = 0;
    gfc.cfg.findPeakSample = 0;

    gfc.sv_qnt.OldValue[0] = 180;
    gfc.sv_qnt.OldValue[1] = 180;
    gfc.sv_qnt.CurrentStep[0] = 4;
    gfc.sv_qnt.CurrentStep[1] = 4;
    gfc.sv_qnt.masking_lower = 1.0;

    /* mf_samples_to_encode = ENCDELAY + POSTDELAY: the encoder delay
    plus the 50% MDCT overlap padding (lame.c:2901). */
    gfc.sv_enc.mf_samples_to_encode = ENCDELAY + POSTDELAY;
    gfc.sv_enc.mf_size = ENCDELAY - MDCTDELAY; /* we pad input with this many 0's */
    gfc.ov_enc.encoder_padding = 0;
    gfc.ov_enc.encoder_delay = ENCDELAY;

    gfc.ov_rpg.RadioGain = 0;
    gfc.ov_rpg.noclipGainChange = 0;
    gfc.ov_rpg.noclipScale = -1.0;

    gfc.ATH = Some(Box::default());
    gfc.sv_rpg.rgdata = Some(Box::default());
    0
}

/// Port of `lame_init_old()` (lame.c:2941): fill `gfp` with the
/// default settings, including the FLAME option defaults. Static
/// in C (`DEPRECATED_OR_OBSOLETE_CODE_REMOVED`).
fn lame_init_old(gfp: &mut LameGlobalFlags) -> i32 {
    crate::util::disable_FPE(); /* disable floating point exceptions */

    *gfp = LameGlobalFlags::default();

    gfp.class_id = LAME_ID;

    /* Global flags.  set defaults here for non-zero values */
    /* see lame.h for description */
    /* set integer values to -1 to mean that LAME will compute the
     * best value, UNLESS the calling program as set it
     * (and the value is no longer -1)
     */
    gfp.strict_ISO = BufferConstraint::MDB_MAXIMUM as i32;

    gfp.mode = MpegMode::NOT_SET;
    gfp.original = 1;
    gfp.samplerate_in = 44100;
    gfp.num_channels = 2;
    gfp.num_samples = MAX_U_32_NUM as u64;

    gfp.write_lame_tag = 1;
    gfp.quality = -1;
    gfp.short_blocks = ShortBlock::short_block_not_set;
    gfp.subblock_gain = -1;

    gfp.lowpassfreq = 0;
    gfp.highpassfreq = 0;
    gfp.lowpasswidth = -1;
    gfp.highpasswidth = -1;

    gfp.VBR = VbrMode::vbr_off;
    gfp.VBR_q = 4;
    gfp.VBR_mean_bitrate_kbps = 128;
    gfp.VBR_min_bitrate_kbps = 0;
    gfp.VBR_max_bitrate_kbps = 0;
    gfp.VBR_hard_min = 0;

    gfp.quant_comp = -1;
    gfp.quant_comp_short = -1;

    gfp.msfix = -1.0;

    gfp.attackthre = -1.0;
    gfp.attackthre_s = -1.0;

    gfp.hf_masking_cap_db = 0.0;
    gfp.hf_masking_cap_freq = 3000.0;
    gfp.near_mono_side_reduction = 0;
    gfp.cbr_keep_bit_budget = 0;
    gfp.flame = Default::default();
    gfp.flame.lookahead = 32;
    gfp.flame.p = 1.265f32;
    gfp.flame.alpha = 0.381f32;
    gfp.flame.tilt = 0.5f32;
    gfp.flame.kappa = 0.683f32;
    gfp.flame.hole_db = 3.5f32;
    gfp.flame.hole_p = 1.0f32;
    gfp.flame.tau = 0.3f32;
    gfp.flame.rho1 = 0.75f32;
    gfp.flame.rho2 = 0.0f32;
    gfp.flame.endval = 1.0f32;
    gfp.flame.mask_blend = 0.4f32;
    gfp.flame.mask_tonal = 12.0f32;
    gfp.flame.mask_up = 8.0f32;
    gfp.flame.mask_lo = 20.0f32;
    gfp.flame.hf_offset = 0.0f32;
    gfp.flame.hf_rolloff = 0.0f32;
    gfp.flame.stereo_hf = 0.0f32;
    gfp.flame.stereo_p_hi = 0.0f32;
    gfp.flame.p_hi = 0.0f32;
    gfp.flame.alpha_band = -1.0f32;
    gfp.flame.hyst = 0.0f32;
    gfp.flame.nn_scale = 0.0f32;
    gfp.flame.mus_nn_scale = 0.0f32;
    gfp.flame.side_mask = -30.0f32;
    gfp.flame.hole_lam_cap = 0.0f32;
    gfp.flame.side_kappa = 0.0f32;
    gfp.flame.side_hfcap = 0.0f32;
    gfp.flame.rdoq = 1;
    gfp.flame.sf_polish = 1;
    gfp.flame.ptstep = 0.5f32;
    gfp.flame.fine = 0.01f32;
    gfp.flame.gdown = 10;
    gfp.flame.gup = 4;
    gfp.flame.iters = 5;
    /* Off: a decoder resuming mid-stream (after a seek) can skip the
    first granule and then apply stale scalefactors to the second,
    producing bursts well above full scale. */
    gfp.flame.scfsi = 0;
    gfp.noise_shaping_amp = -1;

    gfp.scale = 1.0;
    gfp.scale_left = 1.0;
    gfp.scale_right = 1.0;

    gfp.ATHcurve = -1.0;
    gfp.ATHtype = -1; /* default = -1 = set in lame_init_params */
    /* 2 = equal loudness curve */
    gfp.athaa_sensitivity = 0.0; /* no offset */
    gfp.athaa_type = -1;
    gfp.useTemporal = -1;
    gfp.interChRatio = -1.0;

    gfp.findReplayGain = 0;
    gfp.decode_on_the_fly = 0;

    gfp.asm_optimizations.sse = true;
    gfp.asm_optimizations.avx2 = true;
    gfp.vector_routines_request = VECTOR_IMPL_AUTO;

    gfp.preset = 0;

    gfp.write_id3tag_automatic = 1;

    gfp.report.debugf = Some(lame_report_def);
    gfp.report.errorf = Some(lame_report_def);
    gfp.report.msgf = Some(lame_report_def);

    gfp.internal_flags = Some(Box::default());

    let init_failed = match gfp.internal_flags.as_deref_mut() {
        Some(gfc) => lame_init_internal_flags(gfc) < 0,
        None => true,
    };
    if init_failed {
        if let Some(gfc) = gfp.internal_flags.take() {
            freegfc(gfc);
        }
        return -1;
    }
    0
}

/// Port of `lame_init()` (lame.c:3146): create an encoder instance
/// filled with the default settings. `None` is C NULL (allocation
/// failure, unreachable with `Box`).
pub fn lame_init() -> LameT {
    init_log_table();

    let mut gfp = Box::default();

    let ret = lame_init_old(&mut gfp);
    if ret != 0 {
        return None;
    }

    gfp.lame_allocated_gfp = 1;
    Some(gfp)
}

/// Port of `lame_bitrate_kbps()` (lame.c:3204): the bitrate each
/// histogram slot stands for.
pub fn lame_bitrate_kbps(gfp: &LameGlobalFlags, bitrate_kbps: &mut [i32; 14]) {
    if is_lame_global_flags_valid(Some(gfp)) != 0 {
        if let Some(gfc) = gfp.internal_flags.as_deref() {
            if is_lame_internal_flags_valid(gfc) != 0 {
                let cfg = &gfc.cfg;
                if cfg.free_format != 0 {
                    for slot in bitrate_kbps.iter_mut() {
                        *slot = -1;
                    }
                    bitrate_kbps[0] = cfg.avg_bitrate;
                } else {
                    for (i, slot) in bitrate_kbps.iter_mut().enumerate() {
                        *slot = bitrate_table[cfg.version as usize][i + 1];
                    }
                }
            }
        }
    }
}

/// Port of `lame_bitrate_hist()` (lame.c:3233): frames written at
/// each bitrate.
pub fn lame_bitrate_hist(gfp: &LameGlobalFlags, bitrate_count: &mut [i32; 14]) {
    if is_lame_global_flags_valid(Some(gfp)) != 0 {
        if let Some(gfc) = gfp.internal_flags.as_deref() {
            if is_lame_internal_flags_valid(gfc) != 0 {
                let cfg = &gfc.cfg;
                let eov = &gfc.ov_enc;
                if cfg.free_format != 0 {
                    for slot in bitrate_count.iter_mut() {
                        *slot = 0;
                    }
                    bitrate_count[0] = eov.bitrate_channelmode_hist[0][4];
                } else {
                    for (i, slot) in bitrate_count.iter_mut().enumerate() {
                        *slot = eov.bitrate_channelmode_hist[i + 1][4];
                    }
                }
            }
        }
    }
}

/// Port of `lame_stereo_mode_hist()` (lame.c:3266): frames written
/// in each stereo mode, over all bitrates.
pub fn lame_stereo_mode_hist(gfp: &LameGlobalFlags, stmode_count: &mut [i32; 4]) {
    if is_lame_global_flags_valid(Some(gfp)) != 0 {
        if let Some(gfc) = gfp.internal_flags.as_deref() {
            if is_lame_internal_flags_valid(gfc) != 0 {
                let eov = &gfc.ov_enc;
                for (i, slot) in stmode_count.iter_mut().enumerate() {
                    *slot = eov.bitrate_channelmode_hist[15][i];
                }
            }
        }
    }
}

/// Port of `lame_bitrate_stereo_mode_hist()` (lame.c:3292): stereo
/// modes broken down by bitrate.
pub fn lame_bitrate_stereo_mode_hist(
    gfp: &LameGlobalFlags,
    bitrate_stmode_count: &mut [[i32; 4]; 14],
) {
    if is_lame_global_flags_valid(Some(gfp)) != 0 {
        if let Some(gfc) = gfp.internal_flags.as_deref() {
            if is_lame_internal_flags_valid(gfc) != 0 {
                let cfg = &gfc.cfg;
                let eov = &gfc.ov_enc;
                if cfg.free_format != 0 {
                    for row in bitrate_stmode_count.iter_mut() {
                        for slot in row.iter_mut() {
                            *slot = 0;
                        }
                    }
                    for i in 0..4 {
                        bitrate_stmode_count[0][i] = eov.bitrate_channelmode_hist[0][i];
                    }
                } else {
                    for (j, row) in bitrate_stmode_count.iter_mut().enumerate() {
                        for (i, slot) in row.iter_mut().enumerate() {
                            *slot = eov.bitrate_channelmode_hist[j + 1][i];
                        }
                    }
                }
            }
        }
    }
}

/// Port of `lame_block_type_hist()` (lame.c:3330): how often each
/// block type was chosen, over all bitrates.
pub fn lame_block_type_hist(gfp: &LameGlobalFlags, btype_count: &mut [i32; 6]) {
    if is_lame_global_flags_valid(Some(gfp)) != 0 {
        if let Some(gfc) = gfp.internal_flags.as_deref() {
            if is_lame_internal_flags_valid(gfc) != 0 {
                let eov = &gfc.ov_enc;
                for (i, slot) in btype_count.iter_mut().enumerate() {
                    *slot = eov.bitrate_blocktype_hist[15][i];
                }
            }
        }
    }
}

/// Port of `lame_bitrate_block_type_hist()` (lame.c:3357): block
/// types broken down by bitrate.
pub fn lame_bitrate_block_type_hist(
    gfp: &LameGlobalFlags,
    bitrate_btype_count: &mut [[i32; 6]; 14],
) {
    if is_lame_global_flags_valid(Some(gfp)) != 0 {
        if let Some(gfc) = gfp.internal_flags.as_deref() {
            if is_lame_internal_flags_valid(gfc) != 0 {
                let cfg = &gfc.cfg;
                let eov = &gfc.ov_enc;
                if cfg.free_format != 0 {
                    for row in bitrate_btype_count.iter_mut() {
                        for slot in row.iter_mut() {
                            *slot = 0;
                        }
                    }
                    for i in 0..6 {
                        bitrate_btype_count[0][i] = eov.bitrate_blocktype_hist[0][i];
                    }
                } else {
                    for (j, row) in bitrate_btype_count.iter_mut().enumerate() {
                        for (i, slot) in row.iter_mut().enumerate() {
                            *slot = eov.bitrate_blocktype_hist[j + 1][i];
                        }
                    }
                }
            }
        }
    }
}

/* Decoder entry points: excluded from this port (PORTING.md,
mpglib_interface.c is not ported). The stubs below refuse with
LAME_GENERICERROR / None rather than silently mis-decoding. */

/// Stub for `hip_decode_init()` (mpglib_interface.c): the decoder
/// is excluded from this port, so this always returns `None`.
pub fn hip_decode_init() -> HipT {
    None
}

/// Stub for `lame_decode_init()` (mpglib_interface.c): the decoder
/// is excluded from this port, so this always returns `None`.
pub fn lame_decode_init() -> HipT {
    None
}

/// Stub for `hip_decode_exit()` (mpglib_interface.c): the decoder
/// is excluded from this port.
pub fn hip_decode_exit(hip: &mut HipT) -> i32 {
    *hip = None;
    LameErrorcodes::LAME_GENERICERROR as i32
}

/// Stub for `lame_decode()` (mpglib_interface.c): the decoder is
/// excluded from this port; always `LAME_GENERICERROR`.
pub fn lame_decode(_hip: &mut HipT, _mp3buf: &[u8], _pcm_l: &mut [i16], _pcm_r: &mut [i16]) -> i32 {
    LameErrorcodes::LAME_GENERICERROR as i32
}

/// Stub for `lame_decode_headers()` (mpglib_interface.c): the
/// decoder is excluded from this port; always
/// `LAME_GENERICERROR`.
pub fn lame_decode_headers(
    _hip: &mut HipT,
    _mp3buf: &[u8],
    _pcm_l: &mut [i16],
    _pcm_r: &mut [i16],
    _mp3data: &mut crate::api::Mp3dataStruct,
) -> i32 {
    LameErrorcodes::LAME_GENERICERROR as i32
}

/// Stub for `lame_decode1()` (mpglib_interface.c): the decoder is
/// excluded from this port; always `LAME_GENERICERROR`.
pub fn lame_decode1(
    _hip: &mut HipT,
    _mp3buf: &[u8],
    _pcm_l: &mut [i16],
    _pcm_r: &mut [i16],
) -> i32 {
    LameErrorcodes::LAME_GENERICERROR as i32
}

/// Stub for `lame_decode1_headers()` (mpglib_interface.c): the
/// decoder is excluded from this port; always
/// `LAME_GENERICERROR`.
pub fn lame_decode1_headers(
    _hip: &mut HipT,
    _mp3buf: &[u8],
    _pcm_l: &mut [i16],
    _pcm_r: &mut [i16],
    _mp3data: &mut crate::api::Mp3dataStruct,
) -> i32 {
    LameErrorcodes::LAME_GENERICERROR as i32
}

/* end of lame.c */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_defaults_match_c() {
        let gfp = lame_init().expect("lame_init");
        assert_eq!(gfp.class_id, LAME_ID);
        assert_eq!(gfp.lame_allocated_gfp, 1);
        assert_eq!(gfp.samplerate_in, 44100);
        assert_eq!(gfp.num_channels, 2);
        assert_eq!(gfp.mode, MpegMode::NOT_SET);
        assert_eq!(gfp.VBR, VbrMode::vbr_off);
        assert_eq!(gfp.VBR_mean_bitrate_kbps, 128);
        assert_eq!(gfp.quality, -1);
        assert_eq!(gfp.write_lame_tag, 1);
        assert_eq!(gfp.write_id3tag_automatic, 1);
        assert_eq!(gfp.flame.enabled, 0);
        assert_eq!(gfp.flame.lookahead, 32);
        assert_eq!(gfp.flame.p, 1.265f32);
        assert_eq!(gfp.flame.alpha_band, -1.0f32);
        assert_eq!(gfp.flame.scfsi, 0);
        assert_eq!(is_lame_global_flags_valid(Some(&gfp)), 1);
        let gfc = gfp.internal_flags.as_deref().expect("internal flags");
        /* not yet initialized: internal flags are not valid */
        assert_eq!(is_lame_internal_flags_valid(gfc), 0);
        assert_eq!(gfc.sv_enc.mf_samples_to_encode, ENCDELAY + POSTDELAY);
        assert_eq!(gfc.sv_enc.mf_size, ENCDELAY - MDCTDELAY);
        /* C: closing before lame_init_params returns -3, because the
        internal class_id is only set there. */
        assert_eq!(lame_close(&mut Some(gfp)), -3);
    }

    #[test]
    fn validity_checks() {
        assert_eq!(is_lame_global_flags_valid(None), 0);
        let gfp = LameGlobalFlags::default();
        assert_eq!(is_lame_global_flags_valid(Some(&gfp)), 0);
        let mut gfc = LameInternalFlags::default();
        assert_eq!(is_lame_internal_flags_valid(&gfc), 0);
        gfc.class_id = LAME_ID as u64;
        assert_eq!(is_lame_internal_flags_valid(&gfc), 0);
        gfc.lame_init_params_successful = 1;
        assert_eq!(is_lame_internal_flags_valid(&gfc), 1);
    }

    #[test]
    fn init_params_rejects_bad_settings() {
        let mut gfp = lame_init().expect("lame_init");
        gfp.samplerate_in = 0;
        assert_eq!(lame_init_params(&mut gfp), -1);
        /* settings restored for a retry */
        assert_eq!(gfp.samplerate_in, 0);

        let mut gfp = lame_init().expect("lame_init");
        gfp.num_channels = 3;
        assert_eq!(lame_init_params(&mut gfp), -1);

        let mut gfp = lame_init().expect("lame_init");
        gfp.samplerate_out = 12345;
        assert_eq!(lame_init_params(&mut gfp), -1);
    }

    #[test]
    fn encode_before_init_params_is_refused() {
        let mut gfp = lame_init().expect("lame_init");
        let pcm = [0i16; 1152];
        let mut out = [0u8; 8192];
        assert_eq!(
            lame_encode_buffer(&mut gfp, &pcm, &pcm, 1152, &mut out, 8192),
            -3
        );
        assert_eq!(lame_encode_flush(&mut gfp, &mut out, 8192), -3);
        assert_eq!(lame_encode_flush_nogap(&mut gfp, &mut out, 8192), -3);
    }

    #[test]
    fn close_none_and_finish_none() {
        let mut none: LameT = None;
        assert_eq!(lame_close(&mut none), 0);
        let mut out = [0u8; 16];
        assert_eq!(lame_encode_finish(&mut none, &mut out, 16), -3);
    }

    #[test]
    fn pure_helpers() {
        assert_eq!(filter_coef(0.0), 1.0);
        assert_eq!(filter_coef(-1.0), 1.0);
        assert_eq!(filter_coef(2.0), 0.0);
        assert!((filter_coef(0.5) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert_eq!(nspsytune_db(0, 2), 0.0);
        assert_eq!(nspsytune_db(4 << 2, 2), 1.0);
        assert_eq!(nspsytune_db(63 << 2, 2), -0.25);
        assert_eq!(optimum_samplefreq(-1, 44100), 44100);
        assert_eq!(optimum_samplefreq(20000, 44100), 44100);
        assert_eq!(optimum_samplefreq(3000, 44100), 8000);
        assert_eq!(calc_mp3buffer_size_remaining(0, 5), i32::MAX);
        assert_eq!(calc_mp3buffer_size_remaining(100, 30), 70);
        assert_eq!(calc_mp3buffer_size_remaining(100, 100), -1);
        assert_eq!(calc_mp3buffer_size_remaining(-1, 0), -1);
        assert_eq!(fmt_g(44.1), "44.1");
        assert_eq!(fmt_g(0.0), "0");
        assert_eq!(fmt_g(1.0), "1");
    }

    #[test]
    fn podcast_defaults_mono_64k() {
        let mut gfp = lame_init().expect("lame_init");
        gfp.brate = 64;
        gfp.num_channels = 1;
        apply_podcast_defaults(&mut gfp, 1);
        assert_eq!(gfp.samplerate_out, 44100);
        assert_eq!(gfp.quality, 2);
        assert_eq!(gfp.cbr_keep_bit_budget, 1);
        assert_eq!(gfp.noise_shaping_amp, 1);
        assert_eq!(gfp.lowpassfreq, 20000);
        assert_eq!(gfp.lowpasswidth, 2000);
        assert_eq!(gfp.hf_masking_cap_db, -12.0);
        assert_eq!(gfp.flame.enabled, 1);
        assert_eq!(gfp.flame.lookahead, LAME_FLAME_LOOKAHEAD_FRAMES);
        assert_eq!(gfp.flame.mixed_blocks, 0);
        assert_eq!(gfp.flame.alpha_band, 0.29);
        assert_eq!(gfp.flame.p, 0.98);
        assert_eq!(gfp.flame.tilt, 0.8);
    }

    #[test]
    fn podcast_defaults_respect_explicit_options() {
        let mut gfp = lame_init().expect("lame_init");
        gfp.brate = 64;
        gfp.flame.p = 1.5;
        gfp.flame_option_set.p = 1.0;
        gfp.lowpassfreq = 16000;
        gfp.podcast_option_set.lowpassfreq = true;
        apply_podcast_defaults(&mut gfp, 1);
        assert_eq!(gfp.flame.p, 1.5);
        assert_eq!(gfp.lowpassfreq, 16000);
    }

    #[test]
    fn copy_inbuffer_validation() {
        let mut gfp = lame_init().expect("lame_init");
        let gfc = gfp.internal_flags.as_deref_mut().expect("internal flags");
        update_inbuffer_size(gfc, 4);
        gfc.cfg.pcm_transform = [[1.0, 0.0], [0.0, 1.0]];
        let good = [0.5f32, -0.5, 0.25, 0.0];
        assert_eq!(
            lame_copy_inbuffer(
                gfc,
                &good,
                &good,
                4,
                &LAYOUT_IEEE_FLOAT,
                |x| x,
                |l, r| float_is_finite(l) && float_is_finite(r),
                None,
            ),
            0
        );
        assert_eq!(gfc.sv_enc.in_buffer_0[0], 0.5 * 32767.0);
        let bad = [f32::NAN, 0.0, 0.0, 0.0];
        assert_eq!(
            lame_copy_inbuffer(
                gfc,
                &bad,
                &good,
                4,
                &LAYOUT_IEEE_FLOAT,
                |x| x,
                |l, r| float_is_finite(l) && float_is_finite(r),
                None,
            ),
            -1
        );
        let loud = [1.0e9f32, 0.0, 0.0, 0.0];
        assert_eq!(
            lame_copy_inbuffer(
                gfc,
                &loud,
                &good,
                4,
                &LAYOUT_IEEE_FLOAT,
                |x| x,
                |l, r| float_is_finite(l) && float_is_finite(r),
                None,
            ),
            -1
        );
    }
}
