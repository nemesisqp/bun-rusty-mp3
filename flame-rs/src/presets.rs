//! Port of `libmp3lame/presets.c` (FLAME fork of LAME 4.1 beta 1):
//! applying the named/VBR/ABR presets (`apply_preset`,
//! `preset_is_known`) and their tuning tables.
//!
//! The CBR encode path reaches this module through `lame.c`: with
//! `vbr_off` it calls `apply_preset(gfp, mean_bitrate, 0)`, i.e. the
//! ABR table row for the CBR bitrate supplies quant_comp, msfix,
//! short thresholds, scale, masking and ATH adjustments. The VBR
//! rows serve `vbr_mt`/`vbr_mtrh`/`vbr_rh` init the same way.
//!
//! Deviations from C, all on inputs C would read out of bounds or
//! dereference NULL for: an out-of-range VBR quality index or ABR
//! table index returns without applying, and the `cfg.minval` /
//! `cfg.ATHfixpoint` writes are skipped when `internal_flags` is
//! absent (the `lame.c` caller always installs it first).

use crate::api::{LameGlobalFlags, PresetMode, VbrMode};
use crate::set_get;
use crate::tables::full_bitrate_table;
use crate::types::FLOAT;
use crate::util::nearestBitrateFullIndex;

/// Port of the `SET_OPTION(opt, val, def)` macro (presets.c:36):
/// set `opt` to `val` if the caller enforces the preset or the
/// option is still at its default `def`. The C macro short-circuits
/// the getter when `enforce` is set, and compares in `double`
/// (`fabs(lame_get_opt(gfp) - def) > 0`); both are kept here. The
/// getter/setter names are passed explicitly because `macro_rules`
/// cannot paste identifiers the way the C preprocessor does.
macro_rules! set_option {
    ($gfp:expr, $enforce:expr, $get:ident, $set:ident, $val:expr, $def:expr) => {
        // C: enforce || !(fabs(get - def) > 0), short-circuit and
        // NaN case included (fabs(NaN) > 0 is false, so it sets).
        if $enforce != 0 || {
            let differs_from_default = (set_get::$get($gfp) as f64 - $def as f64).abs() > 0.0;
            !differs_from_default
        } {
            let _ = set_get::$set($gfp, $val);
        }
    };
}

/// Port of `min_int()` (presets.c:45).
fn min_int(a: i32, b: i32) -> i32 {
    if a < b {
        return a;
    }
    b
}

/// Port of `max_int()` (presets.c:54).
fn max_int(a: i32, b: i32) -> i32 {
    if a > b {
        return a;
    }
    b
}

/// Port of `vbr_presets_t` (presets.c:65): one row of VBR tuning.
#[derive(Debug, Clone, Copy)]
struct VbrPresetsT {
    vbr_q: i32,
    quant_comp: i32,
    quant_comp_s: i32,
    exp_y: i32,
    /// Short threshold, left/right/mid.
    st_lrm: FLOAT,
    st_s: FLOAT,
    masking_adj: FLOAT,
    masking_adj_short: FLOAT,
    ath_lower: FLOAT,
    ath_curve: FLOAT,
    ath_sensitivity: FLOAT,
    interch: FLOAT,
    safejoint: i32,
    sfb21mod: i32,
    msfix: FLOAT,
    minval: FLOAT,
    ath_fixpoint: FLOAT,
}

/// Port of `vbr_old_switch_map` (presets.c:87): switch mappings for
/// VBR mode `vbr_rh`, one row per quality level 0..=10. Columns:
/// vbr_q, quant_comp, quant_comp_s, expY, st_lrm, st_s,
/// masking_adj, masking_adj_short, ath_lower, ath_curve,
/// ath_sensitivity, interch, safejoint, sfb21mod, msfix, minval,
/// ath_fixpoint.
#[rustfmt::skip]
const VBR_OLD_SWITCH_MAP: [VbrPresetsT; 11] = [
    VbrPresetsT { vbr_q: 0, quant_comp: 9, quant_comp_s: 9, exp_y: 0, st_lrm: 5.20, st_s: 125.0, masking_adj: -4.2, masking_adj_short: -6.3, ath_lower: 4.8, ath_curve: 1.0, ath_sensitivity: 0.0, interch: 0.0, safejoint: 2, sfb21mod: 21, msfix: 0.97, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 1, quant_comp: 9, quant_comp_s: 9, exp_y: 0, st_lrm: 5.30, st_s: 125.0, masking_adj: -3.6, masking_adj_short: -5.6, ath_lower: 4.5, ath_curve: 1.5, ath_sensitivity: 0.0, interch: 0.0, safejoint: 2, sfb21mod: 21, msfix: 1.35, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 2, quant_comp: 9, quant_comp_s: 9, exp_y: 0, st_lrm: 5.60, st_s: 125.0, masking_adj: -2.2, masking_adj_short: -3.5, ath_lower: 2.8, ath_curve: 2.0, ath_sensitivity: 0.0, interch: 0.0, safejoint: 2, sfb21mod: 21, msfix: 1.49, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 3, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 5.80, st_s: 130.0, masking_adj: -1.8, masking_adj_short: -2.8, ath_lower: 2.6, ath_curve: 3.0, ath_sensitivity: -4.0, interch: 0.0, safejoint: 2, sfb21mod: 20, msfix: 1.64, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 4, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 6.00, st_s: 135.0, masking_adj: -0.7, masking_adj_short: -1.1, ath_lower: 1.1, ath_curve: 3.5, ath_sensitivity: -8.0, interch: 0.0, safejoint: 2, sfb21mod: 0, msfix: 1.79, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 5, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 6.40, st_s: 140.0, masking_adj: 0.5, masking_adj_short: 0.4, ath_lower: -7.5, ath_curve: 4.0, ath_sensitivity: -12.0, interch: 0.0002, safejoint: 0, sfb21mod: 0, msfix: 1.95, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 6, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 6.60, st_s: 145.0, masking_adj: 0.67, masking_adj_short: 0.65, ath_lower: -14.7, ath_curve: 6.5, ath_sensitivity: -19.0, interch: 0.0004, safejoint: 0, sfb21mod: 0, msfix: 2.30, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 7, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 6.60, st_s: 145.0, masking_adj: 0.8, masking_adj_short: 0.75, ath_lower: -19.7, ath_curve: 8.0, ath_sensitivity: -22.0, interch: 0.0006, safejoint: 0, sfb21mod: 0, msfix: 2.70, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 8, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 6.60, st_s: 145.0, masking_adj: 1.2, masking_adj_short: 1.15, ath_lower: -27.5, ath_curve: 10.0, ath_sensitivity: -23.0, interch: 0.0007, safejoint: 0, sfb21mod: 0, msfix: 0.0, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 9, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 6.60, st_s: 145.0, masking_adj: 1.6, masking_adj_short: 1.6, ath_lower: -36.0, ath_curve: 11.0, ath_sensitivity: -25.0, interch: 0.0008, safejoint: 0, sfb21mod: 0, msfix: 0.0, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 10, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 6.60, st_s: 145.0, masking_adj: 2.0, masking_adj_short: 2.0, ath_lower: -36.0, ath_curve: 12.0, ath_sensitivity: -25.0, interch: 0.0008, safejoint: 0, sfb21mod: 0, msfix: 0.0, minval: 5.0, ath_fixpoint: 100.0 },
];

/// Port of `vbr_mt_psy_switch_map` (presets.c:102): switch mappings
/// for the MT psy model (`vbr_mt`/`vbr_mtrh`), rows 0..=10, same
/// columns as [`VBR_OLD_SWITCH_MAP`]. The `#if 0` rows 6/7 in the C
/// source are dead and not ported.
#[rustfmt::skip]
const VBR_MT_PSY_SWITCH_MAP: [VbrPresetsT; 11] = [
    VbrPresetsT { vbr_q: 0, quant_comp: 9, quant_comp_s: 9, exp_y: 0, st_lrm: 4.20, st_s: 25.0, masking_adj: -6.8, masking_adj_short: -6.8, ath_lower: 7.1, ath_curve: 1.0, ath_sensitivity: 0.0, interch: 0.0, safejoint: 2, sfb21mod: 31, msfix: 1.000, minval: 5.0, ath_fixpoint: 100.0 },
    VbrPresetsT { vbr_q: 1, quant_comp: 9, quant_comp_s: 9, exp_y: 0, st_lrm: 4.20, st_s: 25.0, masking_adj: -4.8, masking_adj_short: -4.8, ath_lower: 5.4, ath_curve: 1.4, ath_sensitivity: -1.0, interch: 0.0, safejoint: 2, sfb21mod: 27, msfix: 1.122, minval: 5.0, ath_fixpoint: 98.0 },
    VbrPresetsT { vbr_q: 2, quant_comp: 9, quant_comp_s: 9, exp_y: 0, st_lrm: 4.20, st_s: 25.0, masking_adj: -2.6, masking_adj_short: -2.6, ath_lower: 3.7, ath_curve: 2.0, ath_sensitivity: -3.0, interch: 0.0, safejoint: 2, sfb21mod: 23, msfix: 1.288, minval: 5.0, ath_fixpoint: 97.0 },
    VbrPresetsT { vbr_q: 3, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 4.20, st_s: 25.0, masking_adj: -1.6, masking_adj_short: -1.6, ath_lower: 2.0, ath_curve: 2.0, ath_sensitivity: -5.0, interch: 0.0, safejoint: 2, sfb21mod: 18, msfix: 1.479, minval: 5.0, ath_fixpoint: 96.0 },
    VbrPresetsT { vbr_q: 4, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 4.20, st_s: 25.0, masking_adj: -0.0, masking_adj_short: -0.0, ath_lower: 0.0, ath_curve: 2.0, ath_sensitivity: -8.0, interch: 0.0, safejoint: 2, sfb21mod: 12, msfix: 1.698, minval: 5.0, ath_fixpoint: 95.0 },
    VbrPresetsT { vbr_q: 5, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 4.20, st_s: 25.0, masking_adj: 1.3, masking_adj_short: 1.3, ath_lower: -6.0, ath_curve: 3.5, ath_sensitivity: -11.0, interch: 0.0, safejoint: 2, sfb21mod: 8, msfix: 1.950, minval: 5.0, ath_fixpoint: 94.2 },
    VbrPresetsT { vbr_q: 6, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 4.50, st_s: 100.0, masking_adj: 2.2, masking_adj_short: 2.3, ath_lower: -12.0, ath_curve: 6.0, ath_sensitivity: -14.0, interch: 0.0, safejoint: 2, sfb21mod: 4, msfix: 2.239, minval: 3.0, ath_fixpoint: 93.9 },
    VbrPresetsT { vbr_q: 7, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 4.80, st_s: 200.0, masking_adj: 2.7, masking_adj_short: 2.7, ath_lower: -18.0, ath_curve: 9.0, ath_sensitivity: -17.0, interch: 0.0, safejoint: 2, sfb21mod: 0, msfix: 2.570, minval: 1.0, ath_fixpoint: 93.6 },
    VbrPresetsT { vbr_q: 8, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 5.30, st_s: 300.0, masking_adj: 2.8, masking_adj_short: 2.8, ath_lower: -21.0, ath_curve: 10.0, ath_sensitivity: -23.0, interch: 0.0002, safejoint: 0, sfb21mod: 0, msfix: 2.951, minval: 0.0, ath_fixpoint: 93.3 },
    VbrPresetsT { vbr_q: 9, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 6.60, st_s: 300.0, masking_adj: 2.8, masking_adj_short: 2.8, ath_lower: -23.0, ath_curve: 11.0, ath_sensitivity: -25.0, interch: 0.0006, safejoint: 0, sfb21mod: 0, msfix: 3.388, minval: 0.0, ath_fixpoint: 93.3 },
    VbrPresetsT { vbr_q: 10, quant_comp: 9, quant_comp_s: 9, exp_y: 1, st_lrm: 25.00, st_s: 300.0, masking_adj: 2.8, masking_adj_short: 2.8, ath_lower: -25.0, ath_curve: 12.0, ath_sensitivity: -27.0, interch: 0.0025, safejoint: 0, sfb21mod: 0, msfix: 3.500, minval: 0.0, ath_fixpoint: 93.3 },
];

/// Port of `get_vbr_preset()` (presets.c:127): the MT psy table for
/// `vbr_mtrh`/`vbr_mt`, the old table otherwise.
fn get_vbr_preset(v: VbrMode) -> &'static [VbrPresetsT; 11] {
    match v {
        VbrMode::vbr_mtrh | VbrMode::vbr_mt => &VBR_MT_PSY_SWITCH_MAP,
        _ => &VBR_OLD_SWITCH_MAP,
    }
}

/// Port of the `LERP(m)` macro (presets.c:139) for `FLOAT` fields:
/// `p.m = p.m + x * (q.m - p.m)`, all in `float`.
fn lerp(p: FLOAT, q: FLOAT, x: FLOAT) -> FLOAT {
    p + x * (q - p)
}

/// Port of `apply_vbr_preset()` (presets.c:141): interpolate the
/// tuning row for quality `a` (0..=9) by `gfp.VBR_q_frac` towards
/// row `a + 1` and apply it. The C `NOOP(m)` fields (vbr_q,
/// quant_comp, quant_comp_s, expY, safejoint) are not interpolated.
fn apply_vbr_preset(gfp: &mut LameGlobalFlags, a: i32, enforce: i32) {
    let vbr_preset = get_vbr_preset(set_get::lame_get_VBR(gfp));
    let x = gfp.VBR_q_frac;
    let (Some(&row_p), Some(&row_q)) = (
        usize::try_from(a).ok().and_then(|i| vbr_preset.get(i)),
        usize::try_from(a + 1).ok().and_then(|i| vbr_preset.get(i)),
    ) else {
        // C reads vbr_preset[a] / vbr_preset[a + 1] unchecked; the
        // only caller passes (V0 - preset) / 10 with preset in
        // V9..=V0, i.e. a in 0..=9.
        return;
    };
    let mut p = row_p;
    let q = row_q;

    p.st_lrm = lerp(p.st_lrm, q.st_lrm, x);
    p.st_s = lerp(p.st_s, q.st_s, x);
    p.masking_adj = lerp(p.masking_adj, q.masking_adj, x);
    p.masking_adj_short = lerp(p.masking_adj_short, q.masking_adj_short, x);
    p.ath_lower = lerp(p.ath_lower, q.ath_lower, x);
    p.ath_curve = lerp(p.ath_curve, q.ath_curve, x);
    p.ath_sensitivity = lerp(p.ath_sensitivity, q.ath_sensitivity, x);
    p.interch = lerp(p.interch, q.interch, x);
    // LERP(sfb21mod): int field, so C computes in float and the
    // assignment back to int truncates.
    p.sfb21mod = (p.sfb21mod as FLOAT + x * (q.sfb21mod - p.sfb21mod) as FLOAT) as i32;
    p.msfix = lerp(p.msfix, q.msfix, x);
    p.minval = lerp(p.minval, q.minval, x);
    p.ath_fixpoint = lerp(p.ath_fixpoint, q.ath_fixpoint, x);
    let set = &p;

    let _ = set_get::lame_set_VBR_q(gfp, set.vbr_q);
    set_option!(
        gfp,
        enforce,
        lame_get_quant_comp,
        lame_set_quant_comp,
        set.quant_comp,
        -1.0
    );
    set_option!(
        gfp,
        enforce,
        lame_get_quant_comp_short,
        lame_set_quant_comp_short,
        set.quant_comp_s,
        -1.0
    );
    if set.exp_y != 0 {
        let _ = set_get::lame_set_experimentalY(gfp, set.exp_y);
    }
    set_option!(
        gfp,
        enforce,
        lame_get_short_threshold_lrm,
        lame_set_short_threshold_lrm,
        set.st_lrm,
        -1
    );
    set_option!(
        gfp,
        enforce,
        lame_get_short_threshold_s,
        lame_set_short_threshold_s,
        set.st_s,
        -1
    );
    set_option!(
        gfp,
        enforce,
        lame_get_maskingadjust,
        lame_set_maskingadjust,
        set.masking_adj,
        0
    );
    set_option!(
        gfp,
        enforce,
        lame_get_maskingadjust_short,
        lame_set_maskingadjust_short,
        set.masking_adj_short,
        0
    );
    if set_get::lame_get_VBR(gfp) == VbrMode::vbr_mt
        || set_get::lame_get_VBR(gfp) == VbrMode::vbr_mtrh
    {
        let _ = set_get::lame_set_ATHtype(gfp, 5);
    }
    set_option!(
        gfp,
        enforce,
        lame_get_ATHlower,
        lame_set_ATHlower,
        set.ath_lower,
        0
    );
    set_option!(
        gfp,
        enforce,
        lame_get_ATHcurve,
        lame_set_ATHcurve,
        set.ath_curve,
        -1
    );
    set_option!(
        gfp,
        enforce,
        lame_get_athaa_sensitivity,
        lame_set_athaa_sensitivity,
        set.ath_sensitivity,
        0
    );
    if set.interch > 0.0 {
        set_option!(
            gfp,
            enforce,
            lame_get_interChRatio,
            lame_set_interChRatio,
            set.interch,
            -1
        );
    }

    /* parameters for which there is no proper set/get interface */
    if set.safejoint > 0 {
        let _ = set_get::lame_set_exp_nspsytune(gfp, set_get::lame_get_exp_nspsytune(gfp) | 2);
    }
    if set.sfb21mod > 0 {
        let nsp = set_get::lame_get_exp_nspsytune(gfp);
        let val = (nsp >> 20) & 63;
        if val == 0 {
            let sf21mod = (set.sfb21mod << 20) | nsp;
            let _ = set_get::lame_set_exp_nspsytune(gfp, sf21mod);
        }
    }
    // lame_set_msfix takes double in C; the FLOAT promotes.
    set_option!(
        gfp,
        enforce,
        lame_get_msfix,
        lame_set_msfix,
        set.msfix as f64,
        -1
    );

    if enforce == 0 {
        gfp.VBR_q = a;
        gfp.VBR_q_frac = x;
    }
    if let Some(gfc) = gfp.internal_flags.as_deref_mut() {
        gfc.cfg.minval = set.minval;
        /* take care of gain adjustments */
        let abs_scale = (gfp.scale as f64).abs();
        let y = if abs_scale > 0.0 {
            10.0 * abs_scale.log10()
        } else {
            0.0
        };
        gfc.cfg.ATHfixpoint = (set.ath_fixpoint as f64 - y) as FLOAT;
    }
}

/// Port of `abr_presets_t` (presets.c:211): one row of ABR tuning.
#[derive(Debug, Clone, Copy)]
struct AbrPresetsT {
    quant_comp: i32,
    quant_comp_s: i32,
    safejoint: i32,
    nsmsfix: FLOAT,
    /// Short threshold, left/right/mid.
    st_lrm: FLOAT,
    st_s: FLOAT,
    scale: FLOAT,
    masking_adj: FLOAT,
    ath_lower: FLOAT,
    ath_curve: FLOAT,
    interch: FLOAT,
    sfscale: i32,
}

/// Port of `abr_switch_map` (presets.c:231): switch mappings for
/// ABR mode, one row for each entry of `full_bitrate_table`; the
/// trailing comment names its kbps. Columns: quant_comp,
/// quant_comp_s, safejoint, nsmsfix, st_lrm, st_s, scale,
/// masking_adj, ath_lower, ath_curve, interch, sfscale.
#[rustfmt::skip]
const ABR_SWITCH_MAP: [AbrPresetsT; 17] = [
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 0.0, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: -30.0, ath_curve: 11.0, interch: 0.0012, sfscale: 1 }, // 8, impossible to use in stereo
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 0.0, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: -25.0, ath_curve: 11.0, interch: 0.0010, sfscale: 1 }, // 16
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 0.0, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: -20.0, ath_curve: 11.0, interch: 0.0010, sfscale: 1 }, // 24
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 0.0, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: -15.0, ath_curve: 11.0, interch: 0.0010, sfscale: 1 }, // 32
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 0.0, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: -10.0, ath_curve: 11.0, interch: 0.0009, sfscale: 1 }, // 40
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 0.0, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: -10.0, ath_curve: 11.0, interch: 0.0009, sfscale: 1 }, // 48
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 0.0, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: -6.0, ath_curve: 11.0, interch: 0.0008, sfscale: 1 }, // 56
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 0.0, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: -2.0, ath_curve: 11.0, interch: 0.0008, sfscale: 1 }, // 64
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 0.0, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: 0.0, ath_curve: 8.0, interch: 0.0007, sfscale: 1 }, // 80
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 2.50, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: 1.0, ath_curve: 5.5, interch: 0.0006, sfscale: 1 }, // 96
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 2.25, st_lrm: 6.60, st_s: 145.0, scale: 0.95, masking_adj: 0.0, ath_lower: 2.0, ath_curve: 4.5, interch: 0.0005, sfscale: 1 }, // 112
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 0, nsmsfix: 1.95, st_lrm: 6.40, st_s: 140.0, scale: 0.95, masking_adj: 0.0, ath_lower: 3.0, ath_curve: 4.0, interch: 0.0002, sfscale: 1 }, // 128
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 1, nsmsfix: 1.79, st_lrm: 6.00, st_s: 135.0, scale: 0.95, masking_adj: -2.0, ath_lower: 5.0, ath_curve: 3.5, interch: 0.0, sfscale: 1 }, // 160
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 1, nsmsfix: 1.49, st_lrm: 5.60, st_s: 125.0, scale: 0.97, masking_adj: -4.0, ath_lower: 7.0, ath_curve: 3.0, interch: 0.0, sfscale: 0 }, // 192
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 1, nsmsfix: 1.25, st_lrm: 5.20, st_s: 125.0, scale: 0.98, masking_adj: -6.0, ath_lower: 9.0, ath_curve: 2.0, interch: 0.0, sfscale: 0 }, // 224
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 1, nsmsfix: 0.97, st_lrm: 5.20, st_s: 125.0, scale: 1.00, masking_adj: -8.0, ath_lower: 10.0, ath_curve: 1.0, interch: 0.0, sfscale: 0 }, // 256
    AbrPresetsT { quant_comp: 9, quant_comp_s: 9, safejoint: 1, nsmsfix: 0.90, st_lrm: 5.20, st_s: 125.0, scale: 1.00, masking_adj: -10.0, ath_lower: 12.0, ath_curve: 0.0, interch: 0.0, sfscale: 0 }, // 320
];

// C: compiletime_assert(dimension_of(abr_switch_map) ==
// dimension_of(full_bitrate_table)) (presets.c:252).
const _: () = assert!(ABR_SWITCH_MAP.len() == full_bitrate_table.len());

/// Port of `apply_abr_preset()` (presets.c:206): apply the ABR
/// tuning row nearest to `preset` kbps; returns `preset`. This is
/// also the row the CBR path gets, via `apply_preset` from
/// `lame_init_params`.
fn apply_abr_preset(gfp: &mut LameGlobalFlags, preset: i32, enforce: i32) -> i32 {
    let actual_bitrate = preset;

    let r = nearestBitrateFullIndex(preset);
    let Some(row) = usize::try_from(r).ok().and_then(|i| ABR_SWITCH_MAP.get(i)) else {
        // nearestBitrateFullIndex returns a full_bitrate_table
        // index; C indexes abr_switch_map with it unchecked.
        return preset;
    };
    let row = *row;

    let _ = set_get::lame_set_VBR(gfp, VbrMode::vbr_abr);
    let _ = set_get::lame_set_VBR_mean_bitrate_kbps(gfp, actual_bitrate);
    let _ = set_get::lame_set_VBR_mean_bitrate_kbps(
        gfp,
        min_int(set_get::lame_get_VBR_mean_bitrate_kbps(gfp), 320),
    );
    let _ = set_get::lame_set_VBR_mean_bitrate_kbps(
        gfp,
        max_int(set_get::lame_get_VBR_mean_bitrate_kbps(gfp), 8),
    );
    let _ = set_get::lame_set_brate(gfp, set_get::lame_get_VBR_mean_bitrate_kbps(gfp));

    /* parameters for which there is no proper set/get interface */
    if row.safejoint > 0 {
        // safejoint
        let _ = set_get::lame_set_exp_nspsytune(gfp, set_get::lame_get_exp_nspsytune(gfp) | 2);
    }

    if row.sfscale > 0 {
        let _ = set_get::lame_set_sfscale(gfp, 1);
    }

    set_option!(
        gfp,
        enforce,
        lame_get_quant_comp,
        lame_set_quant_comp,
        row.quant_comp,
        -1.0
    );
    set_option!(
        gfp,
        enforce,
        lame_get_quant_comp_short,
        lame_set_quant_comp_short,
        row.quant_comp_s,
        -1.0
    );

    // lame_set_msfix takes double in C; the FLOAT promotes.
    set_option!(
        gfp,
        enforce,
        lame_get_msfix,
        lame_set_msfix,
        row.nsmsfix as f64,
        -1
    );

    set_option!(
        gfp,
        enforce,
        lame_get_short_threshold_lrm,
        lame_set_short_threshold_lrm,
        row.st_lrm,
        -1
    );
    set_option!(
        gfp,
        enforce,
        lame_get_short_threshold_s,
        lame_set_short_threshold_s,
        row.st_s,
        -1
    );

    /* ABR seems to have big problems with clipping, especially at low bitrates */
    /* so we compensate for that here by using a scale value depending on bitrate */
    let _ = set_get::lame_set_scale(gfp, set_get::lame_get_scale(gfp) * row.scale);

    set_option!(
        gfp,
        enforce,
        lame_get_maskingadjust,
        lame_set_maskingadjust,
        row.masking_adj,
        0
    );
    if row.masking_adj > 0.0 {
        // C: masking_adj * .9 is double, narrowed to float by the setter.
        set_option!(
            gfp,
            enforce,
            lame_get_maskingadjust_short,
            lame_set_maskingadjust_short,
            (row.masking_adj as f64 * 0.9) as FLOAT,
            0
        );
    } else {
        // C: masking_adj * 1.1 is double, narrowed to float by the setter.
        set_option!(
            gfp,
            enforce,
            lame_get_maskingadjust_short,
            lame_set_maskingadjust_short,
            (row.masking_adj as f64 * 1.1) as FLOAT,
            0
        );
    }

    set_option!(
        gfp,
        enforce,
        lame_get_ATHlower,
        lame_set_ATHlower,
        row.ath_lower,
        0
    );
    set_option!(
        gfp,
        enforce,
        lame_get_ATHcurve,
        lame_set_ATHcurve,
        row.ath_curve,
        -1
    );

    set_option!(
        gfp,
        enforce,
        lame_get_interChRatio,
        lame_set_interChRatio,
        row.interch,
        -1
    );

    if let Some(gfc) = gfp.internal_flags.as_deref_mut() {
        // C: 5. * (full_bitrate_table[r] / 320.) in double.
        gfc.cfg.minval = (5.0 * (full_bitrate_table[r as usize] as f64 / 320.0)) as FLOAT;
    }

    preset
}

/// Port of `is_vbr_preset()` (presets.c:313): whether a value is one
/// of the VBR quality constants, `V9` to `V0`: 410 to 500 in steps
/// of 10.
fn is_vbr_preset(preset: i32) -> i32 {
    i32::from(
        PresetMode::V9 as i32 <= preset
            && preset <= PresetMode::V0 as i32
            && (PresetMode::V0 as i32 - preset) % 10 == 0,
    )
}

/// Port of `is_abr_preset()` (presets.c:325): whether a value is an
/// average bitrate preset, `ABR_8` to `ABR_320`.
fn is_abr_preset(preset: i32) -> i32 {
    i32::from(PresetMode::ABR_8 as i32 <= preset && preset <= PresetMode::ABR_320 as i32)
}

/// Port of `preset_is_known()` (presets.c:337): whether
/// [`apply_preset`] knows a value: a named preset, a VBR quality
/// constant or an average bitrate. Returns 1 if it is a preset,
/// else 0.
pub fn preset_is_known(preset: i32) -> i32 {
    match preset {
        x if x == PresetMode::R3MIX as i32
            || x == PresetMode::MEDIUM as i32
            || x == PresetMode::MEDIUM_FAST as i32
            || x == PresetMode::STANDARD as i32
            || x == PresetMode::STANDARD_FAST as i32
            || x == PresetMode::EXTREME as i32
            || x == PresetMode::EXTREME_FAST as i32
            || x == PresetMode::INSANE as i32 =>
        {
            1
        }
        _ => i32::from(is_vbr_preset(preset) != 0 || is_abr_preset(preset) != 0),
    }
}

/// Port of `apply_preset()` (presets.c:356): translate the legacy
/// named presets, then apply the VBR or ABR tuning for `preset`;
/// returns the (translated) preset, or the input unchanged with
/// `gfp.preset = 0` when no preset corresponds. `enforce` forces
/// every option over user-set values (see the `SET_OPTION` macro).
pub fn apply_preset(gfp: &mut LameGlobalFlags, preset: i32, enforce: i32) -> i32 {
    let mut preset = preset;
    /* translate legacy presets */
    match preset {
        x if x == PresetMode::R3MIX as i32 => {
            preset = PresetMode::V3 as i32;
            let _ = set_get::lame_set_VBR(gfp, VbrMode::vbr_mtrh);
        }
        x if x == PresetMode::MEDIUM as i32 || x == PresetMode::MEDIUM_FAST as i32 => {
            preset = PresetMode::V4 as i32;
            let _ = set_get::lame_set_VBR(gfp, VbrMode::vbr_mtrh);
        }
        x if x == PresetMode::STANDARD as i32 || x == PresetMode::STANDARD_FAST as i32 => {
            preset = PresetMode::V2 as i32;
            let _ = set_get::lame_set_VBR(gfp, VbrMode::vbr_mtrh);
        }
        x if x == PresetMode::EXTREME as i32 || x == PresetMode::EXTREME_FAST as i32 => {
            preset = PresetMode::V0 as i32;
            let _ = set_get::lame_set_VBR(gfp, VbrMode::vbr_mtrh);
        }
        x if x == PresetMode::INSANE as i32 => {
            preset = 320;
            gfp.preset = preset;
            let _ = apply_abr_preset(gfp, preset, enforce);
            let _ = set_get::lame_set_VBR(gfp, VbrMode::vbr_off);
            return preset;
        }
        _ => {}
    }

    gfp.preset = preset;
    if is_vbr_preset(preset) != 0 {
        apply_vbr_preset(gfp, (PresetMode::V0 as i32 - preset) / 10, enforce);
        return preset;
    }
    if is_abr_preset(preset) != 0 {
        return apply_abr_preset(gfp, preset, enforce);
    }

    gfp.preset = 0; /* no corresponding preset found */
    preset
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LameInternalFlags;

    #[test]
    fn known_presets() {
        for p in [
            PresetMode::R3MIX,
            PresetMode::MEDIUM,
            PresetMode::MEDIUM_FAST,
            PresetMode::STANDARD,
            PresetMode::STANDARD_FAST,
            PresetMode::EXTREME,
            PresetMode::EXTREME_FAST,
            PresetMode::INSANE,
            PresetMode::V9,
            PresetMode::V0,
            PresetMode::ABR_8,
            PresetMode::ABR_320,
        ] {
            assert_eq!(preset_is_known(p as i32), 1, "{p:?}");
        }
        // Every ABR bitrate in range, every VBR step of 10.
        assert_eq!(preset_is_known(64), 1);
        assert_eq!(preset_is_known(450), 1);
        for p in [0, 7, 321, 405, 411, 501, 999, 1008, -64] {
            assert_eq!(preset_is_known(p), 0, "{p}");
        }
    }

    #[test]
    fn tables_match_c_shape() {
        assert_eq!(VBR_OLD_SWITCH_MAP.len(), 11);
        assert_eq!(VBR_MT_PSY_SWITCH_MAP.len(), 11);
        assert_eq!(ABR_SWITCH_MAP.len(), full_bitrate_table.len());
        // Spot rows: V2 old / MT, ABR 64k (index 7) and 320k.
        assert_eq!(VBR_OLD_SWITCH_MAP[2].msfix, 1.49);
        assert_eq!(VBR_MT_PSY_SWITCH_MAP[2].sfb21mod, 23);
        assert_eq!(VBR_MT_PSY_SWITCH_MAP[10].st_lrm, 25.00);
        assert_eq!(ABR_SWITCH_MAP[7].ath_lower, -2.0);
        assert_eq!(ABR_SWITCH_MAP[7].scale, 0.95);
        assert_eq!(ABR_SWITCH_MAP[16].nsmsfix, 0.90);
        assert_eq!(ABR_SWITCH_MAP[16].sfscale, 0);
    }

    #[test]
    fn unknown_preset_clears_gfp_preset() {
        // No set_get call on this path, so it runs before set_get lands.
        let mut gfp = LameGlobalFlags {
            preset: 123,
            ..Default::default()
        };
        assert_eq!(apply_preset(&mut gfp, 999, 0), 999);
        assert_eq!(gfp.preset, 0);
    }

    #[test]
    fn abr_preset_sets_preset_and_minval() {
        let mut gfp = LameGlobalFlags {
            internal_flags: Some(Box::new(LameInternalFlags::default())),
            ..Default::default()
        };
        assert_eq!(apply_preset(&mut gfp, 64, 0), 64);
        assert_eq!(gfp.preset, 64);
        // cfg.minval = 5 * (64 / 320) = 1.0 (presets.c:303).
        let gfc = gfp.internal_flags.as_deref().expect("installed above");
        assert_eq!(gfc.cfg.minval, 1.0);
    }

    #[test]
    fn min_max_int() {
        assert_eq!(min_int(3, 7), 3);
        assert_eq!(min_int(7, 3), 3);
        assert_eq!(max_int(3, 7), 7);
        assert_eq!(max_int(7, 3), 7);
    }
}
