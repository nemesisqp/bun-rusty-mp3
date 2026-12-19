//! Port of `libmp3lame/set_get.c` (FLAME fork of LAME 4.1 beta 1):
//! the `lame_set_*`/`lame_get_*` parameter interface, including the
//! FLAME additions (`lame_set_flame_option`, the podcast-option
//! setters that record explicit overrides in `podcast_option_set`).
//!
//! C pointers become references: setters take
//! `&mut LameGlobalFlags`, getters `&LameGlobalFlags`, so the C
//! NULL case is unrepresentable; the `class_id` validity check
//! (`is_lame_global_flags_valid`) is preserved exactly, including
//! each getter's C fallback value for an invalid instance. C
//! `const char *` parameters are `Option<&str>` (`None` = NULL)
//! and C `const char *` returns are `Option<&'static str>`.
//! `unsigned long` is `u64` (LP64 reference build), `float` is
//! `f32`, `double` is `f64`. C `assert()`s in getters become
//! `debug_assert!`s. Return codes and validation/clamping are
//! C's, unchanged: several setters clamp and still return 0,
//! others clamp and return -1, others reject without storing —
//! see each function.

use crate::api::{
    AsmOptimizations, BufferConstraint, LameErrorcodes, LameGlobalFlags, LameReportFunction,
    MpegMode, PaddingType, VbrMode,
};
use crate::bitstream::compute_flushbits;
use crate::lame::{is_lame_global_flags_valid, is_lame_internal_flags_valid};
use crate::types::{
    double_is_finite, eq, float_is_finite, LameInternalFlags, ShortBlock, VectorImpl,
    MAX_INPUT_SCALE, MAX_U_32_NUM, RESAMPLE_HELD_INPUT, SAMPLES_PER_GRANULE, VECTOR_IMPL_AUTO,
};
use crate::util::{
    vector_impl_count, vector_impl_from_name, vector_impl_known, vector_impl_name,
    vector_impl_name_at, vector_impl_supported, vector_implementation, SmpFrqIndex,
};

/// C `is_lame_global_flags_valid(gfp)` for a non-NULL `gfp`.
fn valid(gfp: &LameGlobalFlags) -> bool {
    is_lame_global_flags_valid(Some(gfp)) != 0
}

/// The internal flags when both C validity checks pass:
/// `is_lame_global_flags_valid(gfp)` and
/// `is_lame_internal_flags_valid(gfp->internal_flags)` (NULL
/// internal flags fail the second check in C).
fn internal_valid(gfp: &LameGlobalFlags) -> Option<&LameInternalFlags> {
    if !valid(gfp) {
        return None;
    }
    let gfc = gfp.internal_flags.as_deref()?;
    if is_lame_internal_flags_valid(gfc) == 0 {
        return None;
    }
    Some(gfc)
}

/// Port of `lame_set_num_samples()` (set_get.c:79).
pub fn lame_set_num_samples(gfp: &mut LameGlobalFlags, num_samples: u64) -> i32 {
    if valid(gfp) {
        gfp.num_samples = num_samples;
        return 0;
    }
    -1
}

/// Port of `lame_get_num_samples()` (set_get.c:96).
pub fn lame_get_num_samples(gfp: &LameGlobalFlags) -> u64 {
    if valid(gfp) {
        return gfp.num_samples;
    }
    0
}

/// Port of `lame_set_in_samplerate()` (set_get.c:134).
pub fn lame_set_in_samplerate(gfp: &mut LameGlobalFlags, in_samplerate: i32) -> i32 {
    if valid(gfp) {
        if in_samplerate < 1 {
            return -1;
        }
        gfp.samplerate_in = in_samplerate;
        return 0;
    }
    -1
}

/// Port of `lame_get_in_samplerate()` (set_get.c:152).
pub fn lame_get_in_samplerate(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.samplerate_in;
    }
    0
}

/// Port of `lame_set_num_channels()` (set_get.c:178).
pub fn lame_set_num_channels(gfp: &mut LameGlobalFlags, num_channels: i32) -> i32 {
    if valid(gfp) {
        if !(1..=2).contains(&num_channels) {
            return -1; /* we don't support more than 2 channels */
        }
        gfp.num_channels = num_channels;
        return 0;
    }
    -1
}

/// Port of `lame_get_num_channels()` (set_get.c:197).
pub fn lame_get_num_channels(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.num_channels;
    }
    0
}

/// Port of `lame_set_scale()` (set_get.c:225).
pub fn lame_set_scale(gfp: &mut LameGlobalFlags, scale: f32) -> i32 {
    if valid(gfp) && float_is_finite(scale) && (-MAX_INPUT_SCALE..=MAX_INPUT_SCALE).contains(&scale)
    {
        gfp.scale = scale;
        return 0;
    }
    -1
}

/// Port of `lame_get_scale()` (set_get.c:243).
pub fn lame_get_scale(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.scale;
    }
    0.0
}

/// Port of `lame_set_scale_left()` (set_get.c:263).
pub fn lame_set_scale_left(gfp: &mut LameGlobalFlags, scale: f32) -> i32 {
    if valid(gfp) && float_is_finite(scale) && (-MAX_INPUT_SCALE..=MAX_INPUT_SCALE).contains(&scale)
    {
        gfp.scale_left = scale;
        return 0;
    }
    -1
}

/// Port of `lame_get_scale_left()` (set_get.c:281).
pub fn lame_get_scale_left(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.scale_left;
    }
    0.0
}

/// Port of `lame_set_scale_right()` (set_get.c:299).
pub fn lame_set_scale_right(gfp: &mut LameGlobalFlags, scale: f32) -> i32 {
    if valid(gfp) && float_is_finite(scale) && (-MAX_INPUT_SCALE..=MAX_INPUT_SCALE).contains(&scale)
    {
        gfp.scale_right = scale;
        return 0;
    }
    -1
}

/// Port of `lame_get_scale_right()` (set_get.c:317).
pub fn lame_get_scale_right(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.scale_right;
    }
    0.0
}

/// Port of `lame_set_out_samplerate()` (set_get.c:352).
pub fn lame_set_out_samplerate(gfp: &mut LameGlobalFlags, out_samplerate: i32) -> i32 {
    if valid(gfp) {
        if out_samplerate != 0 {
            let mut v = 0;
            if SmpFrqIndex(out_samplerate, &mut v) < 0 {
                return -1;
            }
        }
        gfp.samplerate_out = out_samplerate;
        return 0;
    }
    -1
}

/// Port of `lame_get_out_samplerate()` (set_get.c:377).
pub fn lame_get_out_samplerate(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.samplerate_out;
    }
    0
}

/// Port of `lame_set_analysis()` (set_get.c:404).
pub fn lame_set_analysis(gfp: &mut LameGlobalFlags, analysis: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&analysis) {
            return -1;
        }
        gfp.analysis = analysis;
        return 0;
    }
    -1
}

/// Port of `lame_get_analysis()` (set_get.c:427).
pub fn lame_get_analysis(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.analysis));
        return gfp.analysis;
    }
    0
}

/// Port of `lame_set_bWriteVbrTag()` (set_get.c:453).
#[allow(non_snake_case)]
pub fn lame_set_bWriteVbrTag(gfp: &mut LameGlobalFlags, b_write_vbr_tag: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&b_write_vbr_tag) {
            return -1;
        }
        gfp.write_lame_tag = b_write_vbr_tag;
        return 0;
    }
    -1
}

/// Port of `lame_get_bWriteVbrTag()` (set_get.c:476).
#[allow(non_snake_case)]
pub fn lame_get_bWriteVbrTag(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.write_lame_tag));
        return gfp.write_lame_tag;
    }
    0
}

/// Port of `lame_set_decode_only()` (set_get.c:501).
pub fn lame_set_decode_only(gfp: &mut LameGlobalFlags, decode_only: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&decode_only) {
            return -1;
        }
        gfp.decode_only = decode_only;
        return 0;
    }
    -1
}

/// Port of `lame_get_decode_only()` (set_get.c:524).
pub fn lame_get_decode_only(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.decode_only));
        return gfp.decode_only;
    }
    0
}

/// Port of `lame_set_ogg()` (set_get.c:546).
pub fn lame_set_ogg(_gfp: &mut LameGlobalFlags, _ogg: i32) -> i32 {
    -1
}

/// Port of `lame_get_ogg()` (set_get.c:560).
pub fn lame_get_ogg(_gfp: &LameGlobalFlags) -> i32 {
    0
}

/// Port of `lame_set_quality()` (set_get.c:590).
pub fn lame_set_quality(gfp: &mut LameGlobalFlags, quality: i32) -> i32 {
    if valid(gfp) {
        // C clamps into [0, 9] and still returns success.
        gfp.quality = quality.clamp(0, 9);
        return 0;
    }
    -1
}

/// Port of `lame_get_quality()` (set_get.c:614).
pub fn lame_get_quality(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.quality;
    }
    0
}

/// Port of `lame_set_mode()` (set_get.c:643).
pub fn lame_set_mode(gfp: &mut LameGlobalFlags, mode: MpegMode) -> i32 {
    if valid(gfp) {
        if mode as i32 >= MpegMode::MAX_INDICATOR as i32 {
            return -1;
        }
        gfp.mode = mode;
        return 0;
    }
    -1
}

/// Port of `lame_get_mode()` (set_get.c:666).
pub fn lame_get_mode(gfp: &LameGlobalFlags) -> MpegMode {
    if valid(gfp) {
        debug_assert!((gfp.mode as i32) < MpegMode::MAX_INDICATOR as i32);
        return gfp.mode;
    }
    MpegMode::NOT_SET
}

/// Port of `lame_set_mode_automs()` (set_get.c:690).
pub fn lame_set_mode_automs(gfp: &mut LameGlobalFlags, mode_automs: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&mode_automs) {
            return -1;
        }
        // C ignores the value beyond validation and always selects
        // joint stereo.
        let _ = lame_set_mode(gfp, MpegMode::JOINT_STEREO);
        return 0;
    }
    -1
}

/// Port of `lame_get_mode_automs()` (set_get.c:714).
pub fn lame_get_mode_automs(_gfp: &LameGlobalFlags) -> i32 {
    1
}

/// Port of `lame_set_force_ms()` (set_get.c:734).
pub fn lame_set_force_ms(gfp: &mut LameGlobalFlags, force_ms: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&force_ms) {
            return -1;
        }
        gfp.force_ms = force_ms;
        return 0;
    }
    -1
}

/// Port of `lame_get_force_ms()` (set_get.c:757).
pub fn lame_get_force_ms(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.force_ms));
        return gfp.force_ms;
    }
    0
}

/// Port of `lame_set_free_format()` (set_get.c:782).
pub fn lame_set_free_format(gfp: &mut LameGlobalFlags, free_format: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&free_format) {
            return -1;
        }
        gfp.free_format = free_format;
        return 0;
    }
    -1
}

/// Port of `lame_get_free_format()` (set_get.c:805).
pub fn lame_get_free_format(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.free_format));
        return gfp.free_format;
    }
    0
}

/// Port of `lame_set_findReplayGain()` (set_get.c:832).
#[allow(non_snake_case)]
pub fn lame_set_findReplayGain(gfp: &mut LameGlobalFlags, find_replay_gain: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&find_replay_gain) {
            return -1;
        }
        gfp.findReplayGain = find_replay_gain;
        return 0;
    }
    -1
}

/// Port of `lame_get_findReplayGain()` (set_get.c:855).
#[allow(non_snake_case)]
pub fn lame_get_findReplayGain(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.findReplayGain));
        return gfp.findReplayGain;
    }
    0
}

/// Port of `lame_set_decode_on_the_fly()` (set_get.c:883).
pub fn lame_set_decode_on_the_fly(gfp: &mut LameGlobalFlags, _decode_on_the_fly: i32) -> i32 {
    // The reference build has no mpg123 decoder (`#ifndef
    // HAVE_MPG123` in C, decoder excluded per PORTING.md), so this
    // always fails, exactly as in C.
    let _ = valid(gfp);
    -1
}

/// Port of `lame_get_decode_on_the_fly()` (set_get.c:912).
pub fn lame_get_decode_on_the_fly(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.decode_on_the_fly));
        return gfp.decode_on_the_fly;
    }
    0
}

/// Port of `lame_set_findPeakSample()` (set_get.c:931).
#[allow(non_snake_case)]
pub fn lame_set_findPeakSample(gfp: &mut LameGlobalFlags, arg: i32) -> i32 {
    lame_set_decode_on_the_fly(gfp, arg)
}

/// Port of `lame_get_findPeakSample()` (set_get.c:944).
#[allow(non_snake_case)]
pub fn lame_get_findPeakSample(gfp: &LameGlobalFlags) -> i32 {
    lame_get_decode_on_the_fly(gfp)
}

/// Port of `lame_set_ReplayGain_input()` (set_get.c:957).
#[allow(non_snake_case)]
pub fn lame_set_ReplayGain_input(gfp: &mut LameGlobalFlags, arg: i32) -> i32 {
    lame_set_findReplayGain(gfp, arg)
}

/// Port of `lame_get_ReplayGain_input()` (set_get.c:969).
#[allow(non_snake_case)]
pub fn lame_get_ReplayGain_input(gfp: &LameGlobalFlags) -> i32 {
    lame_get_findReplayGain(gfp)
}

/// Port of `lame_set_ReplayGain_decode()` (set_get.c:985).
#[allow(non_snake_case)]
pub fn lame_set_ReplayGain_decode(gfp: &mut LameGlobalFlags, arg: i32) -> i32 {
    // Short-circuit order is C's: if the first setter fails, the
    // second is never applied.
    if lame_set_decode_on_the_fly(gfp, arg) < 0 || lame_set_findReplayGain(gfp, arg) < 0 {
        -1
    } else {
        0
    }
}

/// Port of `lame_get_ReplayGain_decode()` (set_get.c:1001).
#[allow(non_snake_case)]
pub fn lame_get_ReplayGain_decode(gfp: &LameGlobalFlags) -> i32 {
    if lame_get_decode_on_the_fly(gfp) > 0 && lame_get_findReplayGain(gfp) > 0 {
        1
    } else {
        0
    }
}

/// Port of `lame_set_nogap_total()` (set_get.c:1023).
pub fn lame_set_nogap_total(gfp: &mut LameGlobalFlags, the_nogap_total: i32) -> i32 {
    if valid(gfp) {
        gfp.nogap_total = the_nogap_total;
        return 0;
    }
    -1
}

/// Port of `lame_get_nogap_total()` (set_get.c:1038).
pub fn lame_get_nogap_total(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.nogap_total;
    }
    0
}

/// Port of `lame_set_nogap_currentindex()` (set_get.c:1057).
pub fn lame_set_nogap_currentindex(gfp: &mut LameGlobalFlags, the_nogap_index: i32) -> i32 {
    if valid(gfp) {
        gfp.nogap_current = the_nogap_index;
        return 0;
    }
    -1
}

/// Port of `lame_get_nogap_currentindex()` (set_get.c:1072).
pub fn lame_get_nogap_currentindex(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.nogap_current;
    }
    0
}

/// Port of `lame_set_errorf()` (set_get.c:1105).
pub fn lame_set_errorf(gfp: &mut LameGlobalFlags, func: Option<LameReportFunction>) -> i32 {
    if valid(gfp) {
        gfp.report.errorf = func;
        return 0;
    }
    -1
}

/// Port of `lame_set_debugf()` (set_get.c:1124).
pub fn lame_set_debugf(gfp: &mut LameGlobalFlags, func: Option<LameReportFunction>) -> i32 {
    if valid(gfp) {
        gfp.report.debugf = func;
        return 0;
    }
    -1
}

/// Port of `lame_set_msgf()` (set_get.c:1143).
pub fn lame_set_msgf(gfp: &mut LameGlobalFlags, func: Option<LameReportFunction>) -> i32 {
    if valid(gfp) {
        gfp.report.msgf = func;
        return 0;
    }
    -1
}

/// Port of `lame_set_brate()` (set_get.c:1172).
pub fn lame_set_brate(gfp: &mut LameGlobalFlags, brate: i32) -> i32 {
    if valid(gfp) {
        gfp.brate = brate;
        if brate > 320 {
            gfp.disable_reservoir = 1;
        }
        return 0;
    }
    -1
}

/// Port of `lame_get_brate()` (set_get.c:1197).
pub fn lame_get_brate(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.brate;
    }
    0
}

/// Port of `lame_set_compression_ratio()` (set_get.c:1222).
pub fn lame_set_compression_ratio(gfp: &mut LameGlobalFlags, compression_ratio: f32) -> i32 {
    if valid(gfp) && float_is_finite(compression_ratio) {
        gfp.compression_ratio = compression_ratio;
        return 0;
    }
    -1
}

/// Port of `lame_get_compression_ratio()` (set_get.c:1239).
pub fn lame_get_compression_ratio(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.compression_ratio;
    }
    0.0
}

/// Port of `lame_set_copyright()` (set_get.c:1267).
pub fn lame_set_copyright(gfp: &mut LameGlobalFlags, copyright: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&copyright) {
            return -1;
        }
        gfp.copyright = copyright;
        return 0;
    }
    -1
}

/// Port of `lame_get_copyright()` (set_get.c:1289).
pub fn lame_get_copyright(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.copyright));
        return gfp.copyright;
    }
    0
}

/// Port of `lame_set_original()` (set_get.c:1314).
pub fn lame_set_original(gfp: &mut LameGlobalFlags, original: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&original) {
            return -1;
        }
        gfp.original = original;
        return 0;
    }
    -1
}

/// Port of `lame_get_original()` (set_get.c:1336).
pub fn lame_get_original(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.original));
        return gfp.original;
    }
    0
}

/// Port of `lame_set_error_protection()` (set_get.c:1364).
pub fn lame_set_error_protection(gfp: &mut LameGlobalFlags, error_protection: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&error_protection) {
            return -1;
        }
        gfp.error_protection = error_protection;
        return 0;
    }
    -1
}

/// Port of `lame_get_error_protection()` (set_get.c:1387).
pub fn lame_get_error_protection(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.error_protection));
        return gfp.error_protection;
    }
    0
}

/// Port of `lame_set_padding_type()` (set_get.c:1413).
pub fn lame_set_padding_type(_gfp: &mut LameGlobalFlags, _padding_type: PaddingType) -> i32 {
    0
}

/// Port of `lame_get_padding_type()` (set_get.c:1427).
pub fn lame_get_padding_type(_gfp: &LameGlobalFlags) -> PaddingType {
    PaddingType::PAD_ADJUST
}

/// Port of `lame_set_extension()` (set_get.c:1448).
pub fn lame_set_extension(gfp: &mut LameGlobalFlags, extension: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&extension) {
            return -1;
        }
        gfp.extension = extension;
        return 0;
    }
    -1
}

/// Port of `lame_get_extension()` (set_get.c:1469).
pub fn lame_get_extension(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.extension));
        return gfp.extension;
    }
    0
}

/// Port of `lame_set_strict_ISO()` (set_get.c:1502).
#[allow(non_snake_case)]
pub fn lame_set_strict_ISO(gfp: &mut LameGlobalFlags, val: i32) -> i32 {
    if valid(gfp) {
        if val < BufferConstraint::MDB_DEFAULT as i32
            || (BufferConstraint::MDB_MAXIMUM as i32) < val
        {
            return -1;
        }
        gfp.strict_ISO = val;
        return 0;
    }
    -1
}

/// Port of `lame_get_strict_ISO()` (set_get.c:1525).
#[allow(non_snake_case)]
pub fn lame_get_strict_ISO(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.strict_ISO;
    }
    0
}

/// Port of `lame_set_disable_reservoir()` (set_get.c:1558).
pub fn lame_set_disable_reservoir(gfp: &mut LameGlobalFlags, disable_reservoir: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&disable_reservoir) {
            return -1;
        }
        gfp.disable_reservoir = disable_reservoir;
        return 0;
    }
    -1
}

/// Port of `lame_get_disable_reservoir()` (set_get.c:1581).
pub fn lame_get_disable_reservoir(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.disable_reservoir));
        return gfp.disable_reservoir;
    }
    0
}

/// Port of `lame_set_experimentalX()` (set_get.c:1604).
#[allow(non_snake_case)]
pub fn lame_set_experimentalX(gfp: &mut LameGlobalFlags, experimental_x: i32) -> i32 {
    if valid(gfp) {
        let _ = lame_set_quant_comp(gfp, experimental_x);
        let _ = lame_set_quant_comp_short(gfp, experimental_x);
        return 0;
    }
    -1
}

/// Port of `lame_get_experimentalX()` (set_get.c:1624).
#[allow(non_snake_case)]
pub fn lame_get_experimentalX(gfp: &LameGlobalFlags) -> i32 {
    lame_get_quant_comp(gfp)
}

/// Port of `lame_set_quant_comp()` (set_get.c:1651).
pub fn lame_set_quant_comp(gfp: &mut LameGlobalFlags, quant_type: i32) -> i32 {
    if valid(gfp) {
        gfp.podcast_option_set.quant_comp = true;
        gfp.quant_comp = quant_type;
        return 0;
    }
    -1
}

/// Port of `lame_get_quant_comp()` (set_get.c:1668).
pub fn lame_get_quant_comp(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.quant_comp;
    }
    0
}

/// Port of `lame_set_quant_comp_short()` (set_get.c:1690).
pub fn lame_set_quant_comp_short(gfp: &mut LameGlobalFlags, quant_type: i32) -> i32 {
    if valid(gfp) {
        gfp.quant_comp_short = quant_type;
        return 0;
    }
    -1
}

/// Port of `lame_get_quant_comp_short()` (set_get.c:1706).
pub fn lame_get_quant_comp_short(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.quant_comp_short;
    }
    0
}

/// Port of `lame_set_experimentalY()` (set_get.c:1727).
#[allow(non_snake_case)]
pub fn lame_set_experimentalY(gfp: &mut LameGlobalFlags, experimental_y: i32) -> i32 {
    if valid(gfp) {
        gfp.experimentalY = experimental_y;
        return 0;
    }
    -1
}

/// Port of `lame_get_experimentalY()` (set_get.c:1743).
#[allow(non_snake_case)]
pub fn lame_get_experimentalY(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.experimentalY;
    }
    0
}

/// Port of `lame_set_experimentalZ()` (set_get.c:1767).
#[allow(non_snake_case)]
pub fn lame_set_experimentalZ(gfp: &mut LameGlobalFlags, experimental_z: i32) -> i32 {
    if valid(gfp) {
        gfp.experimentalZ = experimental_z;
        return 0;
    }
    -1
}

/// Port of `lame_get_experimentalZ()` (set_get.c:1783).
#[allow(non_snake_case)]
pub fn lame_get_experimentalZ(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.experimentalZ;
    }
    0
}

/// Port of `lame_set_exp_nspsytune()` (set_get.c:1822).
pub fn lame_set_exp_nspsytune(gfp: &mut LameGlobalFlags, exp_nspsytune: i32) -> i32 {
    if valid(gfp) {
        gfp.exp_nspsytune = exp_nspsytune;
        return 0;
    }
    -1
}

/// Port of `lame_get_exp_nspsytune()` (set_get.c:1839).
pub fn lame_get_exp_nspsytune(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.exp_nspsytune;
    }
    0
}

/// Port of `lame_set_VBR()` (set_get.c:1879).
#[allow(non_snake_case)]
pub fn lame_set_VBR(gfp: &mut LameGlobalFlags, vbr: VbrMode) -> i32 {
    if valid(gfp) {
        if vbr as i32 >= VbrMode::vbr_max_indicator as i32 {
            return -1;
        }
        gfp.VBR = vbr;
        return 0;
    }
    -1
}

/// Port of `lame_get_VBR()` (set_get.c:1898).
#[allow(non_snake_case)]
pub fn lame_get_VBR(gfp: &LameGlobalFlags) -> VbrMode {
    if valid(gfp) {
        debug_assert!((gfp.VBR as i32) < VbrMode::vbr_max_indicator as i32);
        return gfp.VBR;
    }
    VbrMode::vbr_off
}

/// Port of `lame_set_VBR_q()` (set_get.c:1927).
#[allow(non_snake_case)]
pub fn lame_set_VBR_q(gfp: &mut LameGlobalFlags, vbr_q: i32) -> i32 {
    if valid(gfp) {
        // C clamps into [0, 9], stores the clamped value, and
        // reports -1 if clamping happened.
        let mut ret = 0;
        let mut vbr_q = vbr_q;
        if vbr_q < 0 {
            ret = -1;
            vbr_q = 0;
        }
        if vbr_q > 9 {
            ret = -1;
            vbr_q = 9;
        }
        gfp.VBR_q = vbr_q;
        gfp.VBR_q_frac = 0.0;
        return ret;
    }
    -1
}

/// Port of `lame_get_VBR_q()` (set_get.c:1955).
#[allow(non_snake_case)]
pub fn lame_get_VBR_q(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..10).contains(&gfp.VBR_q));
        return gfp.VBR_q;
    }
    0
}

/// Port of `lame_set_VBR_quality()` (set_get.c:1983).
#[allow(non_snake_case)]
pub fn lame_set_VBR_quality(gfp: &mut LameGlobalFlags, vbr_q: f32) -> i32 {
    if valid(gfp) && float_is_finite(vbr_q) {
        // C clamps into [0, 9.999], stores the clamped value split
        // into integer/fraction parts, and reports -1 if clamping
        // happened.
        let mut ret = 0;
        let mut vbr_q = vbr_q;
        if vbr_q < 0.0 {
            ret = -1;
            vbr_q = 0.0;
        }
        // C compares against the double literal 9.999 with the
        // float promoted, then assigns it back to float.
        if vbr_q as f64 > 9.999 {
            ret = -1;
            vbr_q = 9.999;
        }
        gfp.VBR_q = vbr_q as i32;
        gfp.VBR_q_frac = vbr_q - gfp.VBR_q as f32;
        return ret;
    }
    -1
}

/// Port of `lame_get_VBR_quality()` (set_get.c:2012).
#[allow(non_snake_case)]
pub fn lame_get_VBR_quality(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.VBR_q as f32 + gfp.VBR_q_frac;
    }
    0.0
}

/// Port of `lame_set_VBR_mean_bitrate_kbps()` (set_get.c:2042).
#[allow(non_snake_case)]
pub fn lame_set_VBR_mean_bitrate_kbps(
    gfp: &mut LameGlobalFlags,
    vbr_mean_bitrate_kbps: i32,
) -> i32 {
    if valid(gfp) {
        gfp.VBR_mean_bitrate_kbps = vbr_mean_bitrate_kbps;
        return 0;
    }
    -1
}

/// Port of `lame_get_VBR_mean_bitrate_kbps()` (set_get.c:2059).
#[allow(non_snake_case)]
pub fn lame_get_VBR_mean_bitrate_kbps(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.VBR_mean_bitrate_kbps;
    }
    0
}

/// Port of `lame_set_VBR_min_bitrate_kbps()` (set_get.c:2090).
#[allow(non_snake_case)]
pub fn lame_set_VBR_min_bitrate_kbps(gfp: &mut LameGlobalFlags, vbr_min_bitrate_kbps: i32) -> i32 {
    if valid(gfp) {
        gfp.VBR_min_bitrate_kbps = vbr_min_bitrate_kbps;
        return 0;
    }
    -1
}

/// Port of `lame_get_VBR_min_bitrate_kbps()` (set_get.c:2108).
#[allow(non_snake_case)]
pub fn lame_get_VBR_min_bitrate_kbps(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.VBR_min_bitrate_kbps;
    }
    0
}

/// Port of `lame_set_VBR_max_bitrate_kbps()` (set_get.c:2134).
#[allow(non_snake_case)]
pub fn lame_set_VBR_max_bitrate_kbps(gfp: &mut LameGlobalFlags, vbr_max_bitrate_kbps: i32) -> i32 {
    if valid(gfp) {
        gfp.VBR_max_bitrate_kbps = vbr_max_bitrate_kbps;
        return 0;
    }
    -1
}

/// Port of `lame_get_VBR_max_bitrate_kbps()` (set_get.c:2152).
#[allow(non_snake_case)]
pub fn lame_get_VBR_max_bitrate_kbps(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.VBR_max_bitrate_kbps;
    }
    0
}

/// Port of `lame_set_VBR_hard_min()` (set_get.c:2177).
#[allow(non_snake_case)]
pub fn lame_set_VBR_hard_min(gfp: &mut LameGlobalFlags, vbr_hard_min: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&vbr_hard_min) {
            return -1;
        }
        gfp.VBR_hard_min = vbr_hard_min;
        return 0;
    }
    -1
}

/// Port of `lame_get_VBR_hard_min()` (set_get.c:2202).
#[allow(non_snake_case)]
pub fn lame_get_VBR_hard_min(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.VBR_hard_min));
        return gfp.VBR_hard_min;
    }
    0
}

/// Port of `lame_set_lowpassfreq()` (set_get.c:2239).
pub fn lame_set_lowpassfreq(gfp: &mut LameGlobalFlags, lowpassfreq: i32) -> i32 {
    if valid(gfp) {
        gfp.podcast_option_set.lowpassfreq = true;
        gfp.lowpassfreq = lowpassfreq;
        return 0;
    }
    -1
}

/// Port of `lame_get_lowpassfreq()` (set_get.c:2257).
pub fn lame_get_lowpassfreq(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.lowpassfreq;
    }
    0
}

/// Port of `lame_set_lowpasswidth()` (set_get.c:2281).
pub fn lame_set_lowpasswidth(gfp: &mut LameGlobalFlags, lowpasswidth: i32) -> i32 {
    if valid(gfp) {
        gfp.podcast_option_set.lowpasswidth = true;
        gfp.lowpasswidth = lowpasswidth;
        return 0;
    }
    -1
}

/// Port of `lame_get_lowpasswidth()` (set_get.c:2300).
pub fn lame_get_lowpasswidth(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.lowpasswidth;
    }
    0
}

/// Port of `lame_set_highpassfreq()` (set_get.c:2326).
pub fn lame_set_highpassfreq(gfp: &mut LameGlobalFlags, highpassfreq: i32) -> i32 {
    if valid(gfp) {
        gfp.highpassfreq = highpassfreq;
        return 0;
    }
    -1
}

/// Port of `lame_get_highpassfreq()` (set_get.c:2343).
pub fn lame_get_highpassfreq(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.highpassfreq;
    }
    0
}

/// Port of `lame_set_highpasswidth()` (set_get.c:2365).
pub fn lame_set_highpasswidth(gfp: &mut LameGlobalFlags, highpasswidth: i32) -> i32 {
    if valid(gfp) {
        gfp.highpasswidth = highpasswidth;
        return 0;
    }
    -1
}

/// Port of `lame_get_highpasswidth()` (set_get.c:2381).
pub fn lame_get_highpasswidth(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.highpasswidth;
    }
    0
}

/// Port of `lame_set_maskingadjust()` (set_get.c:2416).
pub fn lame_set_maskingadjust(gfp: &mut LameGlobalFlags, adjust: f32) -> i32 {
    if valid(gfp) {
        gfp.maskingadjust = adjust;
        return 0;
    }
    -1
}

/// Port of `lame_get_maskingadjust()` (set_get.c:2434).
pub fn lame_get_maskingadjust(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.maskingadjust;
    }
    0.0
}

/// Port of `lame_set_maskingadjust_short()` (set_get.c:2456).
pub fn lame_set_maskingadjust_short(gfp: &mut LameGlobalFlags, adjust: f32) -> i32 {
    if valid(gfp) {
        gfp.maskingadjust_short = adjust;
        return 0;
    }
    -1
}

/// Port of `lame_get_maskingadjust_short()` (set_get.c:2474).
pub fn lame_get_maskingadjust_short(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.maskingadjust_short;
    }
    0.0
}

/// Port of `lame_set_ATHonly()` (set_get.c:2499).
#[allow(non_snake_case)]
pub fn lame_set_ATHonly(gfp: &mut LameGlobalFlags, ath_only: i32) -> i32 {
    if valid(gfp) {
        gfp.ATHonly = ath_only;
        return 0;
    }
    -1
}

/// Port of `lame_get_ATHonly()` (set_get.c:2515).
#[allow(non_snake_case)]
pub fn lame_get_ATHonly(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.ATHonly;
    }
    0
}

/// Port of `lame_set_ATHshort()` (set_get.c:2538).
#[allow(non_snake_case)]
pub fn lame_set_ATHshort(gfp: &mut LameGlobalFlags, ath_short: i32) -> i32 {
    if valid(gfp) {
        gfp.ATHshort = ath_short;
        return 0;
    }
    -1
}

/// Port of `lame_get_ATHshort()` (set_get.c:2554).
#[allow(non_snake_case)]
pub fn lame_get_ATHshort(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.ATHshort;
    }
    0
}

/// Port of `lame_set_noATH()` (set_get.c:2578).
#[allow(non_snake_case)]
pub fn lame_set_noATH(gfp: &mut LameGlobalFlags, no_ath: i32) -> i32 {
    if valid(gfp) {
        gfp.noATH = no_ath;
        return 0;
    }
    -1
}

/// Port of `lame_get_noATH()` (set_get.c:2594).
#[allow(non_snake_case)]
pub fn lame_get_noATH(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.noATH;
    }
    0
}

/// Port of `lame_set_ATHtype()` (set_get.c:2623).
#[allow(non_snake_case)]
pub fn lame_set_ATHtype(gfp: &mut LameGlobalFlags, ath_type: i32) -> i32 {
    if valid(gfp) {
        if !(-1..=5).contains(&ath_type) {
            return -1;
        }
        gfp.ATHtype = ath_type;
        return 0;
    }
    -1
}

/// Port of `lame_get_ATHtype()` (set_get.c:2642).
#[allow(non_snake_case)]
pub fn lame_get_ATHtype(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.ATHtype;
    }
    0
}

/// Port of `lame_set_ATHcurve()` (set_get.c:2669).
#[allow(non_snake_case)]
pub fn lame_set_ATHcurve(gfp: &mut LameGlobalFlags, ath_curve: f32) -> i32 {
    if valid(gfp) {
        gfp.ATHcurve = ath_curve;
        return 0;
    }
    -1
}

/// Port of `lame_get_ATHcurve()` (set_get.c:2687).
#[allow(non_snake_case)]
pub fn lame_get_ATHcurve(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.ATHcurve;
    }
    0.0
}

/// Port of `lame_set_ATHlower()` (set_get.c:2712).
#[allow(non_snake_case)]
pub fn lame_set_ATHlower(gfp: &mut LameGlobalFlags, ath_lower: f32) -> i32 {
    if valid(gfp) && float_is_finite(ath_lower) {
        gfp.ATH_lower_db = ath_lower;
        return 0;
    }
    -1
}

/// Port of `lame_get_ATHlower()` (set_get.c:2728).
#[allow(non_snake_case)]
pub fn lame_get_ATHlower(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.ATH_lower_db;
    }
    0.0
}

/// Port of `lame_set_athaa_type()` (set_get.c:2756).
pub fn lame_set_athaa_type(gfp: &mut LameGlobalFlags, athaa_type: i32) -> i32 {
    if valid(gfp) {
        gfp.athaa_type = athaa_type;
        return 0;
    }
    -1
}

/// Port of `lame_get_athaa_type()` (set_get.c:2773).
pub fn lame_get_athaa_type(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.athaa_type;
    }
    0
}

/// Port of `lame_set_athaa_loudapprox()` (set_get.c:2797).
pub fn lame_set_athaa_loudapprox(_gfp: &mut LameGlobalFlags, _athaa_loudapprox: i32) -> i32 {
    0
}

/// Port of `lame_get_athaa_loudapprox()` (set_get.c:2811).
pub fn lame_get_athaa_loudapprox(_gfp: &LameGlobalFlags) -> i32 {
    2
}

/// Port of `lame_set_athaa_sensitivity()` (set_get.c:2835).
pub fn lame_set_athaa_sensitivity(gfp: &mut LameGlobalFlags, athaa_sensitivity: f32) -> i32 {
    if valid(gfp) && float_is_finite(athaa_sensitivity) {
        gfp.athaa_sensitivity = athaa_sensitivity;
        return 0;
    }
    -1
}

/// Port of `lame_get_athaa_sensitivity()` (set_get.c:2851).
pub fn lame_get_athaa_sensitivity(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.athaa_sensitivity;
    }
    0.0
}

/// Port of `lame_set_cwlimit()` (set_get.c:2872).
pub fn lame_set_cwlimit(_gfp: &mut LameGlobalFlags, _cwlimit: i32) -> i32 {
    0
}

/// Port of `lame_get_cwlimit()` (set_get.c:2886).
pub fn lame_get_cwlimit(_gfp: &LameGlobalFlags) -> i32 {
    0
}

/// Port of `lame_set_allow_diff_short()` (set_get.c:2914).
pub fn lame_set_allow_diff_short(gfp: &mut LameGlobalFlags, allow_diff_short: i32) -> i32 {
    if valid(gfp) {
        gfp.short_blocks = if allow_diff_short != 0 {
            ShortBlock::short_block_allowed
        } else {
            ShortBlock::short_block_coupled
        };
        return 0;
    }
    -1
}

/// Port of `lame_get_allow_diff_short()` (set_get.c:2932).
pub fn lame_get_allow_diff_short(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        if gfp.short_blocks == ShortBlock::short_block_allowed {
            return 1;
        }
        return 0;
    }
    0
}

/// Port of `lame_set_useTemporal()` (set_get.c:2963).
#[allow(non_snake_case)]
pub fn lame_set_useTemporal(gfp: &mut LameGlobalFlags, use_temporal: i32) -> i32 {
    if valid(gfp) && (0..=1).contains(&use_temporal) {
        gfp.useTemporal = use_temporal;
        return 0;
    }
    -1
}

/// Port of `lame_get_useTemporal()` (set_get.c:2988).
#[allow(non_snake_case)]
pub fn lame_get_useTemporal(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=1).contains(&gfp.useTemporal) || gfp.useTemporal == -1);
        return gfp.useTemporal;
    }
    0
}

/// Port of `lame_set_interChRatio()` (set_get.c:3018).
#[allow(non_snake_case)]
pub fn lame_set_interChRatio(gfp: &mut LameGlobalFlags, ratio: f32) -> i32 {
    if valid(gfp) && (0.0..=1.0).contains(&ratio) {
        gfp.interChRatio = ratio;
        return 0;
    }
    -1
}

/// Port of `lame_get_interChRatio()` (set_get.c:3038).
#[allow(non_snake_case)]
pub fn lame_get_interChRatio(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        debug_assert!((0.0..=1.0).contains(&gfp.interChRatio) || eq(gfp.interChRatio as f64, -1.0));
        return gfp.interChRatio;
    }
    0.0
}

/// Port of `lame_set_substep()` (set_get.c:3075).
pub fn lame_set_substep(gfp: &mut LameGlobalFlags, method: i32) -> i32 {
    if valid(gfp) {
        if !(0..=7).contains(&method) {
            return -1;
        }
        gfp.substep_shaping = method;
        return 0;
    }
    -1
}

/// Port of `lame_get_substep()` (set_get.c:3096).
pub fn lame_get_substep(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..=7).contains(&gfp.substep_shaping));
        return gfp.substep_shaping;
    }
    0
}

/// Port of `lame_set_sfscale()` (set_get.c:3123).
pub fn lame_set_sfscale(gfp: &mut LameGlobalFlags, val: i32) -> i32 {
    if valid(gfp) {
        gfp.noise_shaping = if val != 0 { 2 } else { 1 };
        return 0;
    }
    -1
}

/// Port of `lame_get_sfscale()` (set_get.c:3142).
pub fn lame_get_sfscale(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return if gfp.noise_shaping == 2 { 1 } else { 0 };
    }
    0
}

/// Port of `lame_set_subblock_gain()` (set_get.c:3169).
pub fn lame_set_subblock_gain(gfp: &mut LameGlobalFlags, sbgain: i32) -> i32 {
    if valid(gfp) {
        gfp.subblock_gain = sbgain;
        return 0;
    }
    -1
}

/// Port of `lame_get_subblock_gain()` (set_get.c:3187).
pub fn lame_get_subblock_gain(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.subblock_gain;
    }
    0
}

/// Port of `lame_set_no_short_blocks()` (set_get.c:3216).
pub fn lame_set_no_short_blocks(gfp: &mut LameGlobalFlags, no_short_blocks: i32) -> i32 {
    if valid(gfp) && (0..=1).contains(&no_short_blocks) {
        gfp.short_blocks = if no_short_blocks != 0 {
            ShortBlock::short_block_dispensed
        } else {
            ShortBlock::short_block_allowed
        };
        return 0;
    }
    -1
}

/// Port of `lame_get_no_short_blocks()` (set_get.c:3239).
pub fn lame_get_no_short_blocks(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return match gfp.short_blocks {
            ShortBlock::short_block_not_set => -1,
            ShortBlock::short_block_dispensed => 1,
            ShortBlock::short_block_allowed
            | ShortBlock::short_block_coupled
            | ShortBlock::short_block_forced => 0,
        };
    }
    -1
}

/// Port of `lame_set_force_short_blocks()` (set_get.c:3275).
pub fn lame_set_force_short_blocks(gfp: &mut LameGlobalFlags, short_blocks: i32) -> i32 {
    if valid(gfp) {
        if !(0..=1).contains(&short_blocks) {
            return -1;
        }
        if short_blocks == 1 {
            gfp.short_blocks = ShortBlock::short_block_forced;
        } else if gfp.short_blocks == ShortBlock::short_block_forced {
            gfp.short_blocks = ShortBlock::short_block_allowed;
        }
        return 0;
    }
    -1
}

/// Port of `lame_get_force_short_blocks()` (set_get.c:3301).
pub fn lame_get_force_short_blocks(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return match gfp.short_blocks {
            ShortBlock::short_block_not_set => -1,
            ShortBlock::short_block_dispensed
            | ShortBlock::short_block_allowed
            | ShortBlock::short_block_coupled => 0,
            ShortBlock::short_block_forced => 1,
        };
    }
    -1
}

/// Port of `lame_set_flame_option()` (set_get.c:3335).
pub fn lame_set_flame_option(gfp: &mut LameGlobalFlags, name: Option<&str>, value: f64) -> i32 {
    // C: `!is_lame_global_flags_valid(gfp) || !name` rejects; an
    // unknown name also returns -1 and changes nothing. Each known
    // name stores `(type) value` (C cast semantics: truncation for
    // int fields, round-to-nearest for float fields) and marks the
    // option explicitly set in `flame_option_set`.
    if !valid(gfp) {
        return -1;
    }
    let Some(name) = name else {
        return -1;
    };
    match name {
        "enabled" => {
            gfp.flame.enabled = value as i32;
            gfp.flame_option_set.enabled = 1;
        }
        "lookahead" => {
            gfp.flame.lookahead = value as i32;
            gfp.flame_option_set.lookahead = 1;
        }
        "p" => {
            gfp.flame.p = value as f32;
            gfp.flame_option_set.p = 1.0;
        }
        "alpha" => {
            gfp.flame.alpha = value as f32;
            gfp.flame_option_set.alpha = 1.0;
        }
        "tilt" => {
            gfp.flame.tilt = value as f32;
            gfp.flame_option_set.tilt = 1.0;
        }
        "kappa" => {
            gfp.flame.kappa = value as f32;
            gfp.flame_option_set.kappa = 1.0;
        }
        "hole_db" => {
            gfp.flame.hole_db = value as f32;
            gfp.flame_option_set.hole_db = 1.0;
        }
        "hole_p" => {
            gfp.flame.hole_p = value as f32;
            gfp.flame_option_set.hole_p = 1.0;
        }
        "tau" => {
            gfp.flame.tau = value as f32;
            gfp.flame_option_set.tau = 1.0;
        }
        "rho1" => {
            gfp.flame.rho1 = value as f32;
            gfp.flame_option_set.rho1 = 1.0;
        }
        "rho2" => {
            gfp.flame.rho2 = value as f32;
            gfp.flame_option_set.rho2 = 1.0;
        }
        "endval" => {
            gfp.flame.endval = value as f32;
            gfp.flame_option_set.endval = 1.0;
        }
        "ptstep" => {
            gfp.flame.ptstep = value as f32;
            gfp.flame_option_set.ptstep = 1.0;
        }
        "fine" => {
            gfp.flame.fine = value as f32;
            gfp.flame_option_set.fine = 1.0;
        }
        "gdown" => {
            gfp.flame.gdown = value as i32;
            gfp.flame_option_set.gdown = 1;
        }
        "gup" => {
            gfp.flame.gup = value as i32;
            gfp.flame_option_set.gup = 1;
        }
        "iters" => {
            gfp.flame.iters = value as i32;
            gfp.flame_option_set.iters = 1;
        }
        "mask_blend" => {
            gfp.flame.mask_blend = value as f32;
            gfp.flame_option_set.mask_blend = 1.0;
        }
        "mask_tonal" => {
            gfp.flame.mask_tonal = value as f32;
            gfp.flame_option_set.mask_tonal = 1.0;
        }
        "mask_up" => {
            gfp.flame.mask_up = value as f32;
            gfp.flame_option_set.mask_up = 1.0;
        }
        "mask_lo" => {
            gfp.flame.mask_lo = value as f32;
            gfp.flame_option_set.mask_lo = 1.0;
        }
        "hf_offset" => {
            gfp.flame.hf_offset = value as f32;
            gfp.flame_option_set.hf_offset = 1.0;
        }
        "hf_rolloff" => {
            gfp.flame.hf_rolloff = value as f32;
            gfp.flame_option_set.hf_rolloff = 1.0;
        }
        "stereo_hf" => {
            gfp.flame.stereo_hf = value as f32;
            gfp.flame_option_set.stereo_hf = 1.0;
        }
        "stereo_p_hi" => {
            gfp.flame.stereo_p_hi = value as f32;
            gfp.flame_option_set.stereo_p_hi = 1.0;
        }
        "p_hi" => {
            gfp.flame.p_hi = value as f32;
            gfp.flame_option_set.p_hi = 1.0;
        }
        "alpha_band" => {
            gfp.flame.alpha_band = value as f32;
            gfp.flame_option_set.alpha_band = 1.0;
        }
        "hyst" => {
            gfp.flame.hyst = value as f32;
            gfp.flame_option_set.hyst = 1.0;
        }
        "nn_scale" => {
            gfp.flame.nn_scale = value as f32;
            gfp.flame_option_set.nn_scale = 1.0;
        }
        "mus_nn_scale" => {
            gfp.flame.mus_nn_scale = value as f32;
            gfp.flame_option_set.mus_nn_scale = 1.0;
        }
        "side_mask" => {
            gfp.flame.side_mask = value as f32;
            gfp.flame_option_set.side_mask = 1.0;
        }
        "hole_lam_cap" => {
            gfp.flame.hole_lam_cap = value as f32;
            gfp.flame_option_set.hole_lam_cap = 1.0;
        }
        "side_kappa" => {
            gfp.flame.side_kappa = value as f32;
            gfp.flame_option_set.side_kappa = 1.0;
        }
        "side_hfcap" => {
            gfp.flame.side_hfcap = value as f32;
            gfp.flame_option_set.side_hfcap = 1.0;
        }
        "rdoq" => {
            gfp.flame.rdoq = value as i32;
            gfp.flame_option_set.rdoq = 1;
        }
        "sf_polish" => {
            gfp.flame.sf_polish = value as i32;
            gfp.flame_option_set.sf_polish = 1;
        }
        "reset_frame" => {
            gfp.flame.reset_frame = value as i32;
            gfp.flame_option_set.reset_frame = 1;
        }
        "scfsi" => {
            gfp.flame.scfsi = value as i32;
            gfp.flame_option_set.scfsi = 1;
        }
        "verbose" => {
            gfp.flame.verbose = value as i32;
            gfp.flame_option_set.verbose = 1;
        }
        "side_cut" => {
            gfp.flame.side_cut = value as i32;
            gfp.flame_option_set.side_cut = 1;
        }
        "air_mono" => {
            gfp.flame.air_mono = value as f32;
            gfp.flame_option_set.air_mono = 1.0;
        }
        "stereo_air" => {
            gfp.flame.stereo_air = value as i32;
            gfp.flame_option_set.stereo_air = 1;
        }
        "air_target" => {
            gfp.flame.air_target = value as f32;
            gfp.flame_option_set.air_target = 1.0;
        }
        "quad_bias" => {
            gfp.flame.quad_bias = value as f32;
            gfp.flame_option_set.quad_bias = 1.0;
        }
        "short_air" => {
            gfp.flame.short_air = value as f32;
            gfp.flame_option_set.short_air = 1.0;
        }
        "c1_fill" => {
            gfp.flame.c1_fill = value as i32;
            gfp.flame_option_set.c1_fill = 1;
        }
        "sfb21_w" => {
            gfp.flame.sfb21_w = value as f32;
            gfp.flame_option_set.sfb21_w = 1.0;
        }
        "msfix_hi_hz" => {
            gfp.flame.msfix_hi_hz = value as f32;
            gfp.flame_option_set.msfix_hi_hz = 1.0;
        }
        "rdo_ms" => {
            gfp.flame.rdo_ms = value as i32;
            gfp.flame_option_set.rdo_ms = 1;
        }
        "ms_bias" => {
            gfp.flame.ms_bias = value as f32;
            gfp.flame_option_set.ms_bias = 1.0;
        }
        "erb_mix" => {
            gfp.flame.erb_mix = value as f32;
            gfp.flame_option_set.erb_mix = 1.0;
        }
        "mid_boost" => {
            gfp.flame.mid_boost = value as f32;
            gfp.flame_option_set.mid_boost = 1.0;
        }
        "lr_side_nn" => {
            gfp.flame.lr_side_nn = value as i32;
            gfp.flame_option_set.lr_side_nn = 1;
        }
        "start_stop_fold" => {
            gfp.flame.start_stop_fold = value as i32;
            gfp.flame_option_set.start_stop_fold = 1;
        }
        "short_rdoq" => {
            gfp.flame.short_rdoq = value as i32;
            gfp.flame_option_set.short_rdoq = 1;
        }
        "scfsi_polish" => {
            gfp.flame.scfsi_polish = value as i32;
            gfp.flame_option_set.scfsi_polish = 1;
        }
        "mixed_blocks" => {
            gfp.flame.mixed_blocks = value as i32;
            gfp.flame_option_set.mixed_blocks = 1;
        }
        "mid_env" => {
            gfp.flame.mid_env = value as f32;
            gfp.flame_option_set.mid_env = 1.0;
        }
        "mid_env_mode" => {
            gfp.flame.mid_env_mode = value as i32;
            gfp.flame_option_set.mid_env_mode = 1;
        }
        "side_kappa_mid" => {
            gfp.flame.side_kappa_mid = value as f32;
            gfp.flame_option_set.side_kappa_mid = 1.0;
        }
        "mld_scale" => {
            gfp.flame.mld_scale = value as f32;
            gfp.flame_option_set.mld_scale = 1.0;
        }
        "ms_pe_ratio" => {
            gfp.flame.ms_pe_ratio = value as f32;
            gfp.flame_option_set.ms_pe_ratio = 1.0;
        }
        "w3_scale" => {
            gfp.flame.w3_scale = value as f32;
            gfp.flame_option_set.w3_scale = 1.0;
        }
        _ => return -1,
    }
    0
}

/// Port of `lame_set_cbr_keep_bit_budget()` (set_get.c:3410).
pub fn lame_set_cbr_keep_bit_budget(gfp: &mut LameGlobalFlags, on: i32) -> i32 {
    if valid(gfp) {
        gfp.podcast_option_set.cbr_keep_bit_budget = true;
        gfp.cbr_keep_bit_budget = if on != 0 { 1 } else { 0 };
        return 0;
    }
    -1
}

/// Port of `lame_get_cbr_keep_bit_budget()` (set_get.c:3421).
pub fn lame_get_cbr_keep_bit_budget(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.cbr_keep_bit_budget;
    }
    0
}

/// Port of `lame_set_noise_shaping_amp()` (set_get.c:3430).
pub fn lame_set_noise_shaping_amp(gfp: &mut LameGlobalFlags, amp: i32) -> i32 {
    if valid(gfp) {
        if !(-1..=3).contains(&amp) {
            return -1;
        }
        gfp.podcast_option_set.noise_shaping_amp = true;
        gfp.noise_shaping_amp = amp;
        return 0;
    }
    -1
}

/// Port of `lame_get_noise_shaping_amp()` (set_get.c:3443).
pub fn lame_get_noise_shaping_amp(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.noise_shaping_amp;
    }
    -1
}

/// Port of `lame_set_short_threshold_lrm()` (set_get.c:3452).
pub fn lame_set_short_threshold_lrm(gfp: &mut LameGlobalFlags, lrm: f32) -> i32 {
    if valid(gfp) {
        gfp.podcast_option_set.attackthre = true;
        gfp.attackthre = lrm;
        return 0;
    }
    -1
}

/// Port of `lame_get_short_threshold_lrm()` (set_get.c:3472).
pub fn lame_get_short_threshold_lrm(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.attackthre;
    }
    0.0
}

/// Port of `lame_set_short_threshold_s()` (set_get.c:3494).
pub fn lame_set_short_threshold_s(gfp: &mut LameGlobalFlags, s: f32) -> i32 {
    if valid(gfp) {
        gfp.attackthre_s = s;
        return 0;
    }
    -1
}

/// Port of `lame_get_short_threshold_s()` (set_get.c:3512).
pub fn lame_get_short_threshold_s(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.attackthre_s;
    }
    0.0
}

/// Port of `lame_set_short_threshold()` (set_get.c:3536).
pub fn lame_set_short_threshold(gfp: &mut LameGlobalFlags, lrm: f32, s: f32) -> i32 {
    if valid(gfp) {
        let _ = lame_set_short_threshold_lrm(gfp, lrm);
        let _ = lame_set_short_threshold_s(gfp, s);
        return 0;
    }
    -1
}

/// Port of `lame_set_emphasis()` (set_get.c:3568).
pub fn lame_set_emphasis(gfp: &mut LameGlobalFlags, emphasis: i32) -> i32 {
    if valid(gfp) && (0..4).contains(&emphasis) {
        gfp.emphasis = emphasis;
        return 0;
    }
    -1
}

/// Port of `lame_get_emphasis()` (set_get.c:3587).
pub fn lame_get_emphasis(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        debug_assert!((0..4).contains(&gfp.emphasis));
        return gfp.emphasis;
    }
    0
}

/// Port of `lame_get_version()` (set_get.c:3617).
pub fn lame_get_version(gfp: &LameGlobalFlags) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        return gfc.cfg.version;
    }
    0
}

/// Port of `lame_get_encoder_delay()` (set_get.c:3643).
pub fn lame_get_encoder_delay(gfp: &LameGlobalFlags) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        return gfc.ov_enc.encoder_delay;
    }
    0
}

/// Port of `lame_get_encoder_padding()` (set_get.c:3669).
pub fn lame_get_encoder_padding(gfp: &LameGlobalFlags) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        return gfc.ov_enc.encoder_padding;
    }
    0
}

/// Port of `lame_get_framesize()` (set_get.c:3691).
pub fn lame_get_framesize(gfp: &LameGlobalFlags) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        return SAMPLES_PER_GRANULE as i32 * gfc.cfg.mode_gr;
    }
    0
}

/// Port of `lame_get_frameNum()` (set_get.c:3715).
#[allow(non_snake_case)]
pub fn lame_get_frameNum(gfp: &LameGlobalFlags) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        return gfc.ov_enc.frame_number;
    }
    0
}

/// Port of `lame_get_mf_samples_to_encode()` (set_get.c:3738).
pub fn lame_get_mf_samples_to_encode(gfp: &LameGlobalFlags) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        return gfc.sv_enc.mf_samples_to_encode;
    }
    0
}

/// Port of `lame_get_size_mp3buffer()` (set_get.c:3763).
pub fn lame_get_size_mp3buffer(gfp: &LameGlobalFlags) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        let mut size = 0;
        let _ = compute_flushbits(gfc, &mut size);
        return size;
    }
    0
}

/// Port of `lame_get_RadioGain()` (set_get.c:3792).
#[allow(non_snake_case)]
pub fn lame_get_RadioGain(gfp: &LameGlobalFlags) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        return gfc.ov_rpg.RadioGain;
    }
    0
}

/// Port of `lame_get_AudiophileGain()` (set_get.c:3814).
#[allow(non_snake_case)]
pub fn lame_get_AudiophileGain(gfp: &LameGlobalFlags) -> i32 {
    if internal_valid(gfp).is_some() {
        return 0;
    }
    0
}

/// Port of `lame_get_PeakSample()` (set_get.c:3838).
#[allow(non_snake_case)]
pub fn lame_get_PeakSample(gfp: &LameGlobalFlags) -> f32 {
    if let Some(gfc) = internal_valid(gfp) {
        return gfc.ov_rpg.PeakSample;
    }
    0.0
}

/// Port of `lame_get_noclipGainChange()` (set_get.c:3867).
#[allow(non_snake_case)]
pub fn lame_get_noclipGainChange(gfp: &LameGlobalFlags) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        return gfc.ov_rpg.noclipGainChange;
    }
    0
}

/// Port of `lame_get_noclipScale()` (set_get.c:3893).
#[allow(non_snake_case)]
pub fn lame_get_noclipScale(gfp: &LameGlobalFlags) -> f32 {
    if let Some(gfc) = internal_valid(gfp) {
        return gfc.ov_rpg.noclipScale;
    }
    0.0
}

/// Port of `lame_get_totalframes()` (set_get.c:3921).
pub fn lame_get_totalframes(gfp: &LameGlobalFlags) -> i32 {
    let Some(gfc) = internal_valid(gfp) else {
        return 0;
    };
    let cfg = &gfc.cfg;
    if cfg.mode_gr <= 0 {
        // C divides by `576 * mode_gr` here; a non-positive mode_gr
        // is unreachable after lame_init_params and would be UB in
        // C, so report "unknown" instead of panicking.
        return 0;
    }
    let pcm_samples_per_frame: u64 = 576 * cfg.mode_gr as u64;
    let mut pcm_samples_to_encode: u64 = gfp.num_samples;
    let mut frames: i32;
    if pcm_samples_to_encode == MAX_U_32_NUM as u64 || pcm_samples_to_encode == u64::MAX {
        return 0;
    }
    if cfg.samplerate_in != cfg.samplerate_out {
        let mut resampled_samples_to_encode = 0.0f64;
        if cfg.samplerate_in > 0 {
            resampled_samples_to_encode = pcm_samples_to_encode as f64;
            resampled_samples_to_encode *= cfg.samplerate_out as f64;
            resampled_samples_to_encode /= cfg.samplerate_in as f64;
        }
        if resampled_samples_to_encode <= 0.0 {
            return 0;
        }
        let frames_f = (resampled_samples_to_encode / pcm_samples_per_frame as f64).floor();
        if frames_f >= (i32::MAX - 2) as f64 {
            return 0;
        }
        frames = frames_f as i32;
        resampled_samples_to_encode -= frames as f64 * pcm_samples_per_frame as f64;
        pcm_samples_to_encode = resampled_samples_to_encode.ceil() as u64;
    } else {
        if pcm_samples_to_encode / pcm_samples_per_frame >= (i32::MAX - 2) as u64 {
            return 0;
        }
        frames = (pcm_samples_to_encode / pcm_samples_per_frame) as i32;
        pcm_samples_to_encode -= frames as u64 * pcm_samples_per_frame;
    }
    pcm_samples_to_encode += 576;
    let mut end_padding = pcm_samples_per_frame - (pcm_samples_to_encode % pcm_samples_per_frame);
    if end_padding < 576 {
        end_padding += pcm_samples_per_frame;
    }
    pcm_samples_to_encode += end_padding;
    frames += (pcm_samples_to_encode / pcm_samples_per_frame) as i32;
    frames
}

/// Port of `lame_set_preset()` (set_get.c:4017).
pub fn lame_set_preset(gfp: &mut LameGlobalFlags, preset: i32) -> i32 {
    if valid(gfp) {
        if crate::presets::preset_is_known(preset) == 0 {
            return -1;
        }
        gfp.preset = preset;
        return crate::presets::apply_preset(gfp, preset, 1);
    }
    -1
}

/// Port of `lame_set_asm_optimizations()` (set_get.c:4079).
pub fn lame_set_asm_optimizations(gfp: &mut LameGlobalFlags, optim: i32, mode: i32) -> i32 {
    if valid(gfp) {
        let mode = mode == 1;
        match optim {
            x if x == AsmOptimizations::MMX as i32 || x == AsmOptimizations::AMD_3DNOW as i32 => -2,
            x if x == AsmOptimizations::SSE as i32 => {
                gfp.asm_optimizations.sse = mode;
                optim
            }
            x if x == AsmOptimizations::AVX2 as i32 => {
                gfp.asm_optimizations.avx2 = mode;
                optim
            }
            _ => optim,
        }
    } else {
        -1
    }
}

/// Port of `lame_get_asm_optimizations()` (set_get.c:4147).
pub fn lame_get_asm_optimizations(gfp: &LameGlobalFlags, optim: i32) -> i32 {
    if valid(gfp) {
        match optim {
            x if x == AsmOptimizations::MMX as i32 || x == AsmOptimizations::AMD_3DNOW as i32 => 0,
            x if x == AsmOptimizations::SSE as i32 => gfp.asm_optimizations.sse as i32,
            x if x == AsmOptimizations::AVX2 as i32 => gfp.asm_optimizations.avx2 as i32,
            _ => -2,
        }
    } else {
        -1
    }
}

/// Port of `lame_get_num_vector_routines()` (set_get.c:4196).
pub fn lame_get_num_vector_routines() -> i32 {
    vector_impl_count()
}

/// Port of `lame_get_vector_routines_name()` (set_get.c:4232).
pub fn lame_get_vector_routines_name(index: i32) -> Option<&'static str> {
    vector_impl_name_at(index)
}

/// Port of `lame_set_vector_routines()` (set_get.c:4275).
pub fn lame_set_vector_routines(gfp: &mut LameGlobalFlags, name: Option<&str>) -> i32 {
    if !valid(gfp) {
        return -1;
    }
    let Some(name) = name else {
        return -2;
    };
    // C compares with strncmp(name, "auto", sizeof("auto")), i.e.
    // the whole word including its terminator: exact match.
    if name == "auto" {
        gfp.vector_routines_request = VECTOR_IMPL_AUTO;
        return 0;
    }
    if name == "none" {
        gfp.vector_routines_request = VectorImpl::VECTOR_IMPL_NONE as i32;
        return 0;
    }
    let mut impl_ = VectorImpl::VECTOR_IMPL_NONE;
    if vector_impl_from_name(Some(name), &mut impl_) == 0 {
        // Distinguish "never heard of this" (-2) from "this build
        // left it out" (-3), as in C.
        return if vector_impl_known(Some(name)) != 0 {
            -3
        } else {
            -2
        };
    }
    if vector_impl_supported(impl_) == 0 {
        return -4;
    }
    gfp.vector_routines_request = impl_ as i32;
    0
}

/// Port of `lame_get_vector_routines()` (set_get.c:4322).
pub fn lame_get_vector_routines(gfp: &LameGlobalFlags) -> Option<&'static str> {
    let gfc = internal_valid(gfp)?;
    Some(vector_impl_name(vector_implementation(gfc)))
}

/// Port of `lame_set_write_id3tag_automatic()` (set_get.c:4352).
pub fn lame_set_write_id3tag_automatic(gfp: &mut LameGlobalFlags, v: i32) {
    if valid(gfp) {
        gfp.write_id3tag_automatic = v;
    }
}

/// Port of `lame_get_write_id3tag_automatic()` (set_get.c:4368).
pub fn lame_get_write_id3tag_automatic(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.write_id3tag_automatic;
    }
    1
}

/// Port of `lame_set_tune()` (set_get.c:4390).
pub fn lame_set_tune(gfp: &mut LameGlobalFlags, val: f32) {
    if valid(gfp) {
        gfp.tune_value_a = val;
        gfp.tune = 1;
    }
}

/// Port of `lame_set_msfix()` (set_get.c:4418).
pub fn lame_set_msfix(gfp: &mut LameGlobalFlags, msfix: f64) {
    if valid(gfp) && double_is_finite(msfix) {
        gfp.podcast_option_set.msfix = true;
        // C assigns the double to the float field.
        gfp.msfix = msfix as f32;
    }
}

/// Port of `lame_get_msfix()` (set_get.c:4437).
pub fn lame_get_msfix(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.msfix;
    }
    0.0
}

/// Port of `lame_set_preset_expopts()` (set_get.c:4457).
pub fn lame_set_preset_expopts(_gfp: &mut LameGlobalFlags, _preset_expopts: i32) -> i32 {
    0
}

/// Port of `lame_set_hf_masking_cap()` (set_get.c:4467).
pub fn lame_set_hf_masking_cap(gfp: &mut LameGlobalFlags, db: f32) -> i32 {
    if valid(gfp) {
        gfp.podcast_option_set.hf_masking_cap_db = true;
        gfp.hf_masking_cap_db = if db < 0.0 { db } else { 0.0 };
        return 0;
    }
    -1
}

/// Port of `lame_get_hf_masking_cap()` (set_get.c:4478).
pub fn lame_get_hf_masking_cap(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.hf_masking_cap_db;
    }
    0.0
}

/// Port of `lame_set_hf_masking_cap_freq()` (set_get.c:4487).
pub fn lame_set_hf_masking_cap_freq(gfp: &mut LameGlobalFlags, hz: f32) -> i32 {
    if valid(gfp) {
        gfp.podcast_option_set.hf_masking_cap_freq = true;
        gfp.hf_masking_cap_freq = hz;
        return 0;
    }
    -1
}

/// Port of `lame_get_hf_masking_cap_freq()` (set_get.c:4498).
pub fn lame_get_hf_masking_cap_freq(gfp: &LameGlobalFlags) -> f32 {
    if valid(gfp) {
        return gfp.hf_masking_cap_freq;
    }
    0.0
}

/// Port of `lame_set_near_mono_side_reduction()` (set_get.c:4507).
pub fn lame_set_near_mono_side_reduction(gfp: &mut LameGlobalFlags, on: i32) -> i32 {
    if valid(gfp) {
        gfp.podcast_option_set.near_mono_side_reduction = true;
        gfp.near_mono_side_reduction = if on != 0 { 1 } else { 0 };
        return 0;
    }
    -1
}

/// Port of `lame_get_near_mono_side_reduction()` (set_get.c:4518).
pub fn lame_get_near_mono_side_reduction(gfp: &LameGlobalFlags) -> i32 {
    if valid(gfp) {
        return gfp.near_mono_side_reduction;
    }
    0
}

/// Port of `lame_set_preset_notune()` (set_get.c:4527).
pub fn lame_set_preset_notune(_gfp: &mut LameGlobalFlags, _preset_notune: i32) -> i32 {
    0
}

/// Port of `calc_maximum_input_samples_for_buffer_size()` (set_get.c:4535).
fn calc_maximum_input_samples_for_buffer_size(gfc: &LameInternalFlags, buffer_size: usize) -> i32 {
    let cfg = &gfc.cfg;
    if cfg.mode_gr <= 0 || cfg.samplerate_out <= 0 || cfg.samplerate_in <= 0 {
        // C divides by mode_gr and both sample rates; non-positive
        // values are unreachable after lame_init_params and would
        // be UB in C.
        return 0;
    }
    let pcm_samples_per_frame: i32 = SAMPLES_PER_GRANULE as i32 * cfg.mode_gr;
    let mut kbps: i32 = if cfg.samplerate_out < 16000 {
        64
    } else if cfg.samplerate_out < 32000 {
        160
    } else {
        320
    };
    // C: free-format and CBR both take the average bitrate here.
    if cfg.free_format != 0 || cfg.vbr == VbrMode::vbr_off {
        kbps = cfg.avg_bitrate;
    }
    let frames_per_buffer: i32 = {
        let pad: i32 = 1;
        let bpf: i32 = (cfg.version + 1) * 72000 * kbps / cfg.samplerate_out + pad;
        if bpf <= 0 {
            // C would divide by bpf below; unreachable for a
            // resolved configuration.
            return 0;
        }
        let pending: usize = if gfc.bs.buf_byte_idx >= 0 {
            gfc.bs.buf_byte_idx as usize + 1
        } else {
            0
        };
        let room: usize = buffer_size.saturating_sub(pending);
        let whole: usize = room / bpf as usize;
        let held: usize = if cfg.samplerate_in == cfg.samplerate_out {
            0
        } else {
            ((RESAMPLE_HELD_INPUT as f64 * cfg.samplerate_out as f64 / cfg.samplerate_in as f64
                + pcm_samples_per_frame as f64
                - 1.0)
                / pcm_samples_per_frame as f64) as usize
        };
        let reserve: usize = 1 + held;
        let frames: usize = whole.saturating_sub(reserve);
        if frames > i32::MAX as usize {
            i32::MAX
        } else {
            frames as i32
        }
    };
    let ratio = cfg.samplerate_in as f64 / cfg.samplerate_out as f64;
    let samples = pcm_samples_per_frame as f64 * frames_per_buffer as f64 * ratio;
    if samples >= i32::MAX as f64 {
        i32::MAX
    } else {
        samples as i32
    }
}

/// Port of `lame_get_maximum_number_of_samples()` (set_get.c:4607).
pub fn lame_get_maximum_number_of_samples(gfp: &LameGlobalFlags, buffer_size: usize) -> i32 {
    if let Some(gfc) = internal_valid(gfp) {
        return calc_maximum_input_samples_for_buffer_size(gfc, buffer_size);
    }
    LameErrorcodes::LAME_GENERICERROR as i32
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LAME_ID;

    fn valid_gfp() -> LameGlobalFlags {
        LameGlobalFlags {
            class_id: LAME_ID,
            ..Default::default()
        }
    }

    fn with_internal(gfp: &mut LameGlobalFlags) {
        let mut gfc = LameInternalFlags {
            class_id: LAME_ID as u64,
            lame_init_params_successful: 1,
            ..Default::default()
        };
        gfc.cfg.mode_gr = 2;
        gfc.cfg.samplerate_in = 44100;
        gfc.cfg.samplerate_out = 44100;
        gfp.internal_flags = Some(Box::new(gfc));
    }

    #[test]
    fn invalid_instance_rejected_with_c_fallbacks() {
        let mut gfp = LameGlobalFlags::default(); // class_id != LAME_ID
        assert_eq!(lame_set_quality(&mut gfp, 3), -1);
        assert_eq!(lame_get_quality(&gfp), 0);
        assert_eq!(lame_get_mode(&gfp), MpegMode::NOT_SET);
        assert_eq!(lame_get_VBR(&gfp), VbrMode::vbr_off);
        assert_eq!(lame_get_noise_shaping_amp(&gfp), -1);
        assert_eq!(lame_get_no_short_blocks(&gfp), -1);
        assert_eq!(lame_get_write_id3tag_automatic(&gfp), 1);
        assert_eq!(lame_set_flame_option(&mut gfp, Some("enabled"), 1.0), -1);
        assert_eq!(lame_get_maximum_number_of_samples(&gfp, 8192), -1);
        assert_eq!(lame_get_totalframes(&gfp), 0);
        assert_eq!(lame_get_vector_routines(&gfp), None);
    }

    #[test]
    fn input_description_round_trip_and_validation() {
        let mut gfp = valid_gfp();
        assert_eq!(lame_set_num_samples(&mut gfp, 44100), 0);
        assert_eq!(lame_get_num_samples(&gfp), 44100);
        assert_eq!(lame_set_in_samplerate(&mut gfp, 48000), 0);
        assert_eq!(lame_get_in_samplerate(&gfp), 48000);
        assert_eq!(lame_set_in_samplerate(&mut gfp, 0), -1);
        assert_eq!(lame_get_in_samplerate(&gfp), 48000);
        assert_eq!(lame_set_num_channels(&mut gfp, 1), 0);
        assert_eq!(lame_get_num_channels(&gfp), 1);
        assert_eq!(lame_set_num_channels(&mut gfp, 3), -1);
        assert_eq!(lame_set_num_channels(&mut gfp, 0), -1);
        assert_eq!(lame_set_out_samplerate(&mut gfp, 44100), 0);
        assert_eq!(lame_get_out_samplerate(&gfp), 44100);
        assert_eq!(lame_set_out_samplerate(&mut gfp, 12345), -1);
        assert_eq!(lame_set_out_samplerate(&mut gfp, 0), 0);
    }

    #[test]
    fn scale_validation() {
        let mut gfp = valid_gfp();
        assert_eq!(lame_set_scale(&mut gfp, 0.5), 0);
        assert_eq!(lame_get_scale(&gfp), 0.5);
        assert_eq!(lame_set_scale(&mut gfp, f32::NAN), -1);
        assert_eq!(lame_set_scale(&mut gfp, f32::INFINITY), -1);
        assert_eq!(lame_set_scale(&mut gfp, 4097.0), -1);
        assert_eq!(lame_get_scale(&gfp), 0.5);
        assert_eq!(lame_set_scale_left(&mut gfp, -4096.0), 0);
        assert_eq!(lame_get_scale_left(&gfp), -4096.0);
        assert_eq!(lame_set_scale_right(&mut gfp, 4096.0), 0);
        assert_eq!(lame_get_scale_right(&gfp), 4096.0);
    }

    #[test]
    fn bool_and_range_validation() {
        let mut gfp = valid_gfp();
        assert_eq!(lame_set_analysis(&mut gfp, 1), 0);
        assert_eq!(lame_get_analysis(&gfp), 1);
        assert_eq!(lame_set_analysis(&mut gfp, 2), -1);
        assert_eq!(lame_set_bWriteVbrTag(&mut gfp, 1), 0);
        assert_eq!(lame_get_bWriteVbrTag(&gfp), 1);
        assert_eq!(lame_set_copyright(&mut gfp, -1), -1);
        assert_eq!(lame_set_ATHtype(&mut gfp, -1), 0);
        assert_eq!(lame_get_ATHtype(&gfp), -1);
        assert_eq!(lame_set_ATHtype(&mut gfp, 6), -1);
        assert_eq!(lame_set_strict_ISO(&mut gfp, 2), 0);
        assert_eq!(lame_set_strict_ISO(&mut gfp, 3), -1);
        assert_eq!(lame_set_substep(&mut gfp, 7), 0);
        assert_eq!(lame_get_substep(&gfp), 7);
        assert_eq!(lame_set_substep(&mut gfp, 8), -1);
        assert_eq!(lame_set_emphasis(&mut gfp, 3), 0);
        assert_eq!(lame_set_emphasis(&mut gfp, 4), -1);
        assert_eq!(lame_set_useTemporal(&mut gfp, 2), -1);
        assert_eq!(lame_set_interChRatio(&mut gfp, 0.5), 0);
        assert_eq!(lame_get_interChRatio(&gfp), 0.5);
        assert_eq!(lame_set_interChRatio(&mut gfp, 1.5), -1);
        assert_eq!(lame_set_mode(&mut gfp, MpegMode::MONO), 0);
        assert_eq!(lame_get_mode(&gfp), MpegMode::MONO);
        assert_eq!(lame_set_mode(&mut gfp, MpegMode::MAX_INDICATOR), -1);
        assert_eq!(lame_set_VBR(&mut gfp, VbrMode::vbr_abr), 0);
        assert_eq!(lame_get_VBR(&gfp), VbrMode::vbr_abr);
        assert_eq!(lame_set_VBR(&mut gfp, VbrMode::vbr_max_indicator), -1);
    }

    #[test]
    fn clamping_setters_match_c_return_codes() {
        let mut gfp = valid_gfp();
        // quality: clamps, returns 0
        assert_eq!(lame_set_quality(&mut gfp, -5), 0);
        assert_eq!(lame_get_quality(&gfp), 0);
        assert_eq!(lame_set_quality(&mut gfp, 99), 0);
        assert_eq!(lame_get_quality(&gfp), 9);
        // VBR_q: clamps, returns -1, clears fraction
        assert_eq!(lame_set_VBR_quality(&mut gfp, 2.5), 0);
        assert_eq!(lame_get_VBR_quality(&gfp), 2.5);
        assert_eq!(lame_set_VBR_q(&mut gfp, 10), -1);
        assert_eq!(lame_get_VBR_q(&gfp), 9);
        assert_eq!(lame_get_VBR_quality(&gfp), 9.0);
        assert_eq!(lame_set_VBR_q(&mut gfp, -1), -1);
        assert_eq!(lame_get_VBR_q(&gfp), 0);
        // VBR_quality: clamps to 9.999, returns -1; NaN rejected
        assert_eq!(lame_set_VBR_quality(&mut gfp, 10.0), -1);
        assert!((lame_get_VBR_quality(&gfp) - 9.999).abs() < 1e-6);
        assert_eq!(lame_set_VBR_quality(&mut gfp, f32::NAN), -1);
        assert!((lame_get_VBR_quality(&gfp) - 9.999).abs() < 1e-6);
    }

    #[test]
    fn brate_over_320_disables_reservoir() {
        let mut gfp = valid_gfp();
        assert_eq!(lame_set_brate(&mut gfp, 128), 0);
        assert_eq!(lame_get_disable_reservoir(&gfp), 0);
        assert_eq!(lame_set_brate(&mut gfp, 321), 0);
        assert_eq!(lame_get_brate(&gfp), 321);
        assert_eq!(lame_get_disable_reservoir(&gfp), 1);
    }

    #[test]
    fn podcast_option_flags_recorded() {
        let mut gfp = valid_gfp();
        assert!(!gfp.podcast_option_set.quant_comp);
        assert_eq!(lame_set_quant_comp(&mut gfp, 1), 0);
        assert!(gfp.podcast_option_set.quant_comp);
        assert_eq!(lame_get_quant_comp(&gfp), 1);
        assert_eq!(lame_set_lowpassfreq(&mut gfp, 18000), 0);
        assert!(gfp.podcast_option_set.lowpassfreq);
        assert_eq!(lame_get_lowpassfreq(&gfp), 18000);
        assert_eq!(lame_set_cbr_keep_bit_budget(&mut gfp, 5), 0);
        assert!(gfp.podcast_option_set.cbr_keep_bit_budget);
        assert_eq!(lame_get_cbr_keep_bit_budget(&gfp), 1);
        assert_eq!(lame_set_noise_shaping_amp(&mut gfp, 3), 0);
        assert!(gfp.podcast_option_set.noise_shaping_amp);
        assert_eq!(lame_get_noise_shaping_amp(&gfp), 3);
        assert_eq!(lame_set_noise_shaping_amp(&mut gfp, 4), -1);
        assert_eq!(lame_set_short_threshold(&mut gfp, 4.4, 25.0), 0);
        assert!(gfp.podcast_option_set.attackthre);
        assert_eq!(lame_get_short_threshold_lrm(&gfp), 4.4);
        assert_eq!(lame_get_short_threshold_s(&gfp), 25.0);
        assert_eq!(lame_set_near_mono_side_reduction(&mut gfp, 7), 0);
        assert!(gfp.podcast_option_set.near_mono_side_reduction);
        assert_eq!(lame_get_near_mono_side_reduction(&gfp), 1);
    }

    #[test]
    fn flame_option_int_float_unknown_and_null() {
        let mut gfp = valid_gfp();
        assert_eq!(lame_set_flame_option(&mut gfp, Some("enabled"), 1.9), 0);
        assert_eq!(gfp.flame.enabled, 1); // C (int) cast truncates
        assert_eq!(gfp.flame_option_set.enabled, 1);
        assert_eq!(lame_set_flame_option(&mut gfp, Some("kappa"), 0.25), 0);
        assert_eq!(gfp.flame.kappa, 0.25);
        assert_eq!(gfp.flame_option_set.kappa, 1.0);
        assert_eq!(lame_set_flame_option(&mut gfp, Some("w3_scale"), -1.0), 0);
        assert_eq!(gfp.flame.w3_scale, -1.0);
        assert_eq!(lame_set_flame_option(&mut gfp, Some("nope"), 1.0), -1);
        assert_eq!(lame_set_flame_option(&mut gfp, None, 1.0), -1);
        assert_eq!(lame_set_flame_option(&mut gfp, Some(""), 1.0), -1);
    }

    #[test]
    fn msfix_and_hf_masking_cap() {
        let mut gfp = valid_gfp();
        lame_set_msfix(&mut gfp, f64::NAN);
        assert!(!gfp.podcast_option_set.msfix);
        lame_set_msfix(&mut gfp, 2.5);
        assert!(gfp.podcast_option_set.msfix);
        assert_eq!(lame_get_msfix(&gfp), 2.5);
        assert_eq!(lame_set_hf_masking_cap(&mut gfp, 3.0), 0);
        assert_eq!(lame_get_hf_masking_cap(&gfp), 0.0); // positive clamps to 0
        assert_eq!(lame_set_hf_masking_cap(&mut gfp, -6.0), 0);
        assert_eq!(lame_get_hf_masking_cap(&gfp), -6.0);
        assert_eq!(lame_set_hf_masking_cap_freq(&mut gfp, 12000.0), 0);
        assert!(gfp.podcast_option_set.hf_masking_cap_freq);
        assert_eq!(lame_get_hf_masking_cap_freq(&gfp), 12000.0);
    }

    #[test]
    fn short_block_state_transitions() {
        let mut gfp = valid_gfp();
        assert_eq!(lame_get_no_short_blocks(&gfp), 0); // allowed by default
        assert_eq!(lame_set_no_short_blocks(&mut gfp, 1), 0);
        assert_eq!(lame_get_no_short_blocks(&gfp), 1);
        assert_eq!(lame_get_force_short_blocks(&gfp), 0);
        assert_eq!(lame_set_force_short_blocks(&mut gfp, 1), 0);
        assert_eq!(lame_get_force_short_blocks(&gfp), 1);
        assert_eq!(lame_get_no_short_blocks(&gfp), 0);
        assert_eq!(lame_set_force_short_blocks(&mut gfp, 0), 0);
        assert_eq!(gfp.short_blocks, ShortBlock::short_block_allowed);
        assert_eq!(lame_set_allow_diff_short(&mut gfp, 0), 0);
        assert_eq!(gfp.short_blocks, ShortBlock::short_block_coupled);
        assert_eq!(lame_get_allow_diff_short(&gfp), 0);
        assert_eq!(lame_set_allow_diff_short(&mut gfp, 1), 0);
        assert_eq!(lame_get_allow_diff_short(&gfp), 1);
        assert_eq!(lame_set_no_short_blocks(&mut gfp, 2), -1);
    }

    #[test]
    fn c_quirks_preserved() {
        let mut gfp = valid_gfp();
        // mode_automs ignores its value, always joint stereo
        assert_eq!(lame_set_mode_automs(&mut gfp, 0), 0);
        assert_eq!(lame_get_mode(&gfp), MpegMode::JOINT_STEREO);
        assert_eq!(lame_get_mode_automs(&gfp), 1);
        assert_eq!(lame_set_mode_automs(&mut gfp, 2), -1);
        // no mpg123 decoder in this build
        assert_eq!(lame_set_decode_on_the_fly(&mut gfp, 1), -1);
        assert_eq!(lame_set_ReplayGain_decode(&mut gfp, 1), -1);
        assert_eq!(lame_get_findReplayGain(&gfp), 0); // short-circuit: not set
                                                      // constant/no-op accessors
        assert_eq!(lame_set_ogg(&mut gfp, 1), -1);
        assert_eq!(lame_get_ogg(&gfp), 0);
        assert_eq!(lame_set_padding_type(&mut gfp, PaddingType::PAD_NO), 0);
        assert_eq!(lame_get_padding_type(&gfp), PaddingType::PAD_ADJUST);
        assert_eq!(lame_get_athaa_loudapprox(&gfp), 2);
        assert_eq!(lame_get_cwlimit(&gfp), 0);
        assert_eq!(lame_set_preset_expopts(&mut gfp, 1), 0);
        assert_eq!(lame_set_preset_notune(&mut gfp, 1), 0);
        // experimentalX drives both quant_comp fields
        assert_eq!(lame_set_experimentalX(&mut gfp, 2), 0);
        assert_eq!(lame_get_quant_comp(&gfp), 2);
        assert_eq!(lame_get_quant_comp_short(&gfp), 2);
        assert_eq!(lame_get_experimentalX(&gfp), 2);
        // sfscale maps onto noise_shaping 2/1
        assert_eq!(lame_set_sfscale(&mut gfp, 1), 0);
        assert_eq!(gfp.noise_shaping, 2);
        assert_eq!(lame_get_sfscale(&gfp), 1);
        assert_eq!(lame_set_sfscale(&mut gfp, 0), 0);
        assert_eq!(gfp.noise_shaping, 1);
        assert_eq!(lame_get_sfscale(&gfp), 0);
    }

    #[test]
    fn report_callbacks_and_tune() {
        fn dummy(_msg: &str) {}
        let mut gfp = valid_gfp();
        assert_eq!(lame_set_msgf(&mut gfp, Some(dummy)), 0);
        assert!(gfp.report.msgf.is_some());
        assert_eq!(lame_set_errorf(&mut gfp, None), 0);
        assert!(gfp.report.errorf.is_none());
        lame_set_tune(&mut gfp, 1.5);
        assert_eq!(gfp.tune, 1);
        assert_eq!(gfp.tune_value_a, 1.5);
        lame_set_write_id3tag_automatic(&mut gfp, 0);
        assert_eq!(lame_get_write_id3tag_automatic(&gfp), 0);
    }

    #[test]
    fn asm_and_vector_routines() {
        let mut gfp = valid_gfp();
        assert_eq!(
            lame_set_asm_optimizations(&mut gfp, AsmOptimizations::SSE as i32, 1),
            AsmOptimizations::SSE as i32
        );
        assert_eq!(
            lame_get_asm_optimizations(&gfp, AsmOptimizations::SSE as i32),
            1
        );
        assert_eq!(
            lame_set_asm_optimizations(&mut gfp, AsmOptimizations::MMX as i32, 1),
            -2
        );
        assert_eq!(
            lame_get_asm_optimizations(&gfp, AsmOptimizations::MMX as i32),
            0
        );
        assert_eq!(lame_set_asm_optimizations(&mut gfp, 99, 1), 99);
        assert_eq!(lame_get_asm_optimizations(&gfp, 99), -2);

        assert_eq!(lame_set_vector_routines(&mut gfp, Some("auto")), 0);
        assert_eq!(gfp.vector_routines_request, VECTOR_IMPL_AUTO);
        assert_eq!(lame_set_vector_routines(&mut gfp, Some("none")), 0);
        assert_eq!(
            gfp.vector_routines_request,
            VectorImpl::VECTOR_IMPL_NONE as i32
        );
        assert_eq!(lame_set_vector_routines(&mut gfp, None), -2);
        assert_eq!(lame_set_vector_routines(&mut gfp, Some("bogus")), -2);
        // Known name, but this build's table is empty (scalar only).
        assert_eq!(lame_set_vector_routines(&mut gfp, Some("avx2")), -3);
        assert_eq!(lame_get_num_vector_routines(), 0);
        assert_eq!(lame_get_vector_routines_name(0), None);
    }

    #[test]
    fn internal_getters_and_totalframes() {
        let mut gfp = valid_gfp();
        assert_eq!(lame_get_version(&gfp), 0); // no internal flags yet
        assert_eq!(lame_get_framesize(&gfp), 0);
        with_internal(&mut gfp);
        if let Some(gfc) = gfp.internal_flags.as_deref_mut() {
            gfc.cfg.version = 1;
            gfc.ov_enc.encoder_delay = 576;
            gfc.ov_enc.frame_number = 7;
        }
        assert_eq!(lame_get_version(&gfp), 1);
        assert_eq!(lame_get_encoder_delay(&gfp), 576);
        assert_eq!(lame_get_framesize(&gfp), 1152);
        assert_eq!(lame_get_frameNum(&gfp), 7);
        assert_eq!(lame_get_vector_routines(&gfp), Some("none"));
        // 44100 samples, 1152/frame: 38 full + padding to 40 total
        assert_eq!(lame_set_num_samples(&mut gfp, 44100), 0);
        assert_eq!(lame_get_totalframes(&gfp), 40);
        assert_eq!(lame_set_num_samples(&mut gfp, MAX_U_32_NUM as u64), 0);
        assert_eq!(lame_get_totalframes(&gfp), 0);
    }

    #[test]
    fn maximum_number_of_samples() {
        let mut gfp = valid_gfp();
        with_internal(&mut gfp);
        if let Some(gfc) = gfp.internal_flags.as_deref_mut() {
            gfc.cfg.version = 1;
            gfc.cfg.avg_bitrate = 128;
            gfc.bs.buf_byte_idx = -1;
        }
        // bpf = 2*72000*128/44100 + 1 = 418; 10000/418 = 23 frames,
        // minus 1 reserve = 22 frames * 1152 samples.
        assert_eq!(lame_get_maximum_number_of_samples(&gfp, 10000), 25344);
        assert_eq!(lame_get_maximum_number_of_samples(&gfp, 0), 0);
    }
}
