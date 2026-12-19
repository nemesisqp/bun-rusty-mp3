//! Port of `libmp3lame/reservoir.c` (+ declarations in
//! `reservoir.h`): the Layer III bit reservoir accounting —
//! per-frame reservoir limits, per-granule target/extra bit
//! budgets, and end-of-frame stuffing/drain calculation.
//! Copyright (c) 1999-2000 Mark Taylor. LGPL-2.0-or-later, same
//! as the C source.
//!
//! Translation notes (PORTING.md: faithful first):
//! - Function and field names are identical to C, including the
//!   mixed-case ones (`ResvFrameBegin`, `ResvSize`, ...).
//! - All accounting is `int` (`i32`) arithmetic exactly as in C,
//!   including truncating division. The two places C mixes a
//!   `double` literal into an `int` (`ResvMax *= 0.9` and
//!   `targBits -= .1 * mean_bits` in `ResvMaxBits`) compute in
//!   `f64` and truncate on assignment back to `i32`, as C does.
//! - C `assert` becomes `debug_assert!`.
//! - The `gfc->pinfo` writes in `ResvFrameBegin` (frame-analyzer
//!   statistics) are omitted: `PlottingData` is an opaque stub in
//!   this port because the analyzer is out of scope (see
//!   PORTING.md), so the fields do not exist to write. They do
//!   not affect encoding.

#![allow(non_snake_case)]

use crate::bitstream::getframebits;
use crate::types::{GrInfo, LameInternalFlags, Min, SubstepShapingBits};

/// Port of `ResvFrameBegin` (reservoir.c:83): called (repeatedly)
/// at the beginning of a frame. Updates the maximum size of the
/// reservoir (`sv_enc.ResvMax`), writes the target bits per
/// granule to `mean_bits`, and returns the maximum number of
/// bits available for encoding the current frame
/// (`fullFrameBits`).
pub fn ResvFrameBegin(gfc: &mut LameInternalFlags, mean_bits: &mut i32) -> i32 {
    let frameLength = getframebits(gfc);
    let cfg = &gfc.cfg;
    let esv = &mut gfc.sv_enc;
    let l3_side = &mut gfc.l3_side;

    let meanBits = (frameLength - cfg.sideinfo_len * 8) / cfg.mode_gr;

    // Meaning of the variables (reservoir.c:104-141):
    //   resvLimit: bits that can be stored in previous frame(s)
    //     due to the main_data_begin counter size (9 bits
    //     MPEG-1, 8 bits MPEG-2).
    //   maxmp3buf: bits allowed to encode one frame
    //     (cfg.buffer_constraint).
    //   fullFrameBits: maximum bits available for this frame.
    //   mean_bits: target bits per granule.
    //   esv.ResvMax / esv.ResvSize: maximum / current reservoir.
    //   l3_side.resvDrain_pre / resvDrain_post: ancillary
    //     (stuffing) bits to add to the previous / this frame.

    /* main_data_begin has 9 bits in MPEG-1, 8 bits MPEG-2 */
    let resvLimit = (8 * 256) * cfg.mode_gr - 8;

    /* maximum allowed frame size.  dont use more than this number of
    bits, even if the frame has the space for them: */
    let maxmp3buf = cfg.buffer_constraint;
    esv.ResvMax = maxmp3buf - frameLength;
    if esv.ResvMax > resvLimit {
        esv.ResvMax = resvLimit;
    }
    if esv.ResvMax < 0 || cfg.disable_reservoir != 0 {
        esv.ResvMax = 0;
    }

    let mut fullFrameBits = meanBits * cfg.mode_gr + Min(esv.ResvSize, esv.ResvMax);

    if fullFrameBits > maxmp3buf {
        fullFrameBits = maxmp3buf;
    }

    debug_assert!(0 == esv.ResvMax % 8);
    debug_assert!(esv.ResvMax >= 0);

    l3_side.resvDrain_pre = 0;

    // C also records pinfo->mean_bits / pinfo->resvsize here when
    // the analyzer is attached; omitted, see module docs.
    *mean_bits = meanBits;
    fullFrameBits
}

/// Port of `ResvMaxBits` (reservoir.c:175): writes the target
/// number of bits to use for one granule to `targ_bits` and the
/// amount extra available from the reservoir to `extra_bits`.
/// `gr0_spent` is nonzero when the first granule already spent
/// from the reservoir and must be compensated. Mark Taylor 4/99.
pub fn ResvMaxBits(
    gfc: &mut LameInternalFlags,
    mean_bits: i32,
    targ_bits: &mut i32,
    extra_bits: &mut i32,
    gr0_spent: i32,
) {
    let cfg = &gfc.cfg;
    let esv = &gfc.sv_enc;
    let mut ResvSize = esv.ResvSize;
    let mut ResvMax = esv.ResvMax;

    /* compensate the saved bits used in the first granule */
    if gr0_spent != 0 {
        ResvSize += mean_bits;
    }

    if gfc.sv_qnt.substep_shaping & SubstepShapingBits::SUBSTEP_TRUNCATE as i32 != 0 {
        // C: ResvMax *= 0.9 (double math, truncated back to int).
        ResvMax = (ResvMax as f64 * 0.9) as i32;
    }

    let mut targBits = mean_bits;
    let add_bits;

    /* extra bits if the reservoir is almost full */
    if ResvSize * 10 > ResvMax * 9 {
        add_bits = ResvSize - (ResvMax * 9) / 10;
        targBits += add_bits;
        gfc.sv_qnt.substep_shaping |= SubstepShapingBits::SUBSTEP_RESV_FULL as i32;
    } else {
        add_bits = 0;
        gfc.sv_qnt.substep_shaping &= SubstepShapingBits::SUBSTEP_USER_BITS as i32;
        /* build up reservoir.  this builds the reservoir a little slower
         * than FhG.  It could simple be mean_bits/15, but this was rigged
         * to always produce 100 (the old value) at 128kbs */
        if cfg.disable_reservoir == 0
            && gfc.sv_qnt.substep_shaping & SubstepShapingBits::SUBSTEP_TRUNCATE as i32 == 0
        {
            // C: targBits -= .1 * mean_bits (double, truncated).
            targBits = (targBits as f64 - 0.1 * mean_bits as f64) as i32;
        }
    }

    /* amount from the reservoir we are allowed to use. ISO says 6/10 */
    let mut extraBits = if ResvSize < (esv.ResvMax * 6) / 10 {
        ResvSize
    } else {
        (esv.ResvMax * 6) / 10
    };
    extraBits -= add_bits;

    if extraBits < 0 {
        extraBits = 0;
    }

    *targ_bits = targBits;
    *extra_bits = extraBits;
}

/// Port of `ResvAdjust` (reservoir.c:226): called after a
/// granule's bit allocation; readjusts the size of the reservoir
/// to reflect the granule's usage.
pub fn ResvAdjust(gfc: &mut LameInternalFlags, gi: &GrInfo) {
    gfc.sv_enc.ResvSize -= gi.huffman.part2_3_length + gi.quant.part2_length;
}

/// Port of `ResvFrameEnd` (reservoir.c:239): called after all
/// granules in a frame have been allocated. Makes sure the
/// reservoir size is within limits, possibly by adding stuffing
/// bits (drained into the previous frame's ancillary data first,
/// then this frame's).
pub fn ResvFrameEnd(gfc: &mut LameInternalFlags, mean_bits: i32) {
    let cfg = &gfc.cfg;
    let esv = &mut gfc.sv_enc;
    let l3_side = &mut gfc.l3_side;

    esv.ResvSize += mean_bits * cfg.mode_gr;
    let mut stuffingBits = 0;
    l3_side.resvDrain_post = 0;
    l3_side.resvDrain_pre = 0;

    /* we must be byte aligned */
    let mut over_bits = esv.ResvSize % 8;
    if over_bits != 0 {
        stuffingBits += over_bits;
    }

    over_bits = (esv.ResvSize - stuffingBits) - esv.ResvMax;
    if over_bits > 0 {
        debug_assert!(0 == over_bits % 8);
        debug_assert!(over_bits >= 0);
        stuffingBits += over_bits;
    }

    /* drain as many bits as possible into previous frame ancillary data
     * In particular, in VBR mode ResvMax may have changed, and we have
     * to make sure main_data_begin does not create a reservoir bigger
     * than ResvMax  mt 4/00*/
    {
        let mdb_bytes = Min(l3_side.main_data_begin * 8, stuffingBits) / 8;
        l3_side.resvDrain_pre += 8 * mdb_bytes;
        stuffingBits -= 8 * mdb_bytes;
        esv.ResvSize -= 8 * mdb_bytes;
        l3_side.main_data_begin -= mdb_bytes;
    }
    /* drain the rest into this frames ancillary data */
    l3_side.resvDrain_post += stuffingBits;
    esv.ResvSize -= stuffingBits;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gfc_with_reservoir(resv_size: i32, resv_max: i32) -> LameInternalFlags {
        let mut gfc = LameInternalFlags::default();
        gfc.sv_enc.ResvSize = resv_size;
        gfc.sv_enc.ResvMax = resv_max;
        gfc
    }

    #[test]
    fn resv_adjust_subtracts_granule_bits() {
        let mut gfc = gfc_with_reservoir(1000, 4088);
        let mut gi = GrInfo::default();
        gi.huffman.part2_3_length = 300;
        gi.quant.part2_length = 50;
        ResvAdjust(&mut gfc, &gi);
        assert_eq!(gfc.sv_enc.ResvSize, 650);
    }

    #[test]
    fn resv_max_bits_builds_up_reservoir() {
        // Empty reservoir: target is mean_bits minus 10% so the
        // reservoir builds up; nothing extra is available.
        let mut gfc = gfc_with_reservoir(0, 4088);
        let (mut targ, mut extra) = (0, 0);
        ResvMaxBits(&mut gfc, 1000, &mut targ, &mut extra, 0);
        assert_eq!(targ, 900);
        assert_eq!(extra, 0);
        assert_eq!(gfc.sv_qnt.substep_shaping, 0);
    }

    #[test]
    fn resv_max_bits_extra_capped_at_six_tenths() {
        // gr0_spent compensates ResvSize 500 -> 1500; extra is
        // that full amount (below the 6/10 cap of 2452).
        let mut gfc = gfc_with_reservoir(500, 4088);
        let (mut targ, mut extra) = (0, 0);
        ResvMaxBits(&mut gfc, 1000, &mut targ, &mut extra, 1);
        assert_eq!(targ, 900);
        assert_eq!(extra, 1500);

        // Above the cap, extra is (4088 * 6) / 10 = 2452.
        let mut gfc = gfc_with_reservoir(3000, 4088);
        ResvMaxBits(&mut gfc, 1000, &mut targ, &mut extra, 0);
        assert_eq!(targ, 900);
        assert_eq!(extra, 2452);
    }

    #[test]
    fn resv_max_bits_almost_full_drains_into_target() {
        // ResvSize 4000 > 9/10 of ResvMax 4088 (= 3679): the
        // excess 321 bits are added to the target, subtracted
        // from extra (2452 - 321), and SUBSTEP_RESV_FULL is set.
        let mut gfc = gfc_with_reservoir(4000, 4088);
        let (mut targ, mut extra) = (0, 0);
        ResvMaxBits(&mut gfc, 1000, &mut targ, &mut extra, 0);
        assert_eq!(targ, 1321);
        assert_eq!(extra, 2131);
        assert_eq!(
            gfc.sv_qnt.substep_shaping,
            SubstepShapingBits::SUBSTEP_RESV_FULL as i32
        );
    }

    #[test]
    fn resv_max_bits_truncate_skips_buildup() {
        // SUBSTEP_TRUNCATE: local ResvMax scales by 0.9 and the
        // 10% build-up subtraction is skipped; the user bit
        // survives the SUBSTEP_USER_BITS mask.
        let mut gfc = gfc_with_reservoir(0, 4088);
        gfc.sv_qnt.substep_shaping = SubstepShapingBits::SUBSTEP_TRUNCATE as i32;
        let (mut targ, mut extra) = (0, 0);
        ResvMaxBits(&mut gfc, 1000, &mut targ, &mut extra, 0);
        assert_eq!(targ, 1000);
        assert_eq!(extra, 0);
        assert_eq!(
            gfc.sv_qnt.substep_shaping,
            SubstepShapingBits::SUBSTEP_TRUNCATE as i32
        );
    }

    #[test]
    fn resv_max_bits_disabled_reservoir_skips_buildup() {
        let mut gfc = gfc_with_reservoir(0, 0);
        gfc.cfg.disable_reservoir = 1;
        let (mut targ, mut extra) = (0, 0);
        ResvMaxBits(&mut gfc, 1000, &mut targ, &mut extra, 0);
        assert_eq!(targ, 1000);
        assert_eq!(extra, 0);
    }

    #[test]
    fn resv_frame_end_byte_aligns_with_stuffing() {
        // ResvSize 100 + 2*1000 = 2100; 2100 % 8 = 4 stuffing
        // bits, all drained into this frame (main_data_begin
        // covers 80 bits but stuffing is not a whole byte, so
        // nothing drains into the previous frame).
        let mut gfc = gfc_with_reservoir(100, 4088);
        gfc.cfg.mode_gr = 2;
        gfc.l3_side.main_data_begin = 10;
        ResvFrameEnd(&mut gfc, 1000);
        assert_eq!(gfc.sv_enc.ResvSize, 2096);
        assert_eq!(gfc.l3_side.resvDrain_pre, 0);
        assert_eq!(gfc.l3_side.resvDrain_post, 4);
        assert_eq!(gfc.l3_side.main_data_begin, 10);
    }

    #[test]
    fn resv_frame_end_drains_over_max_pre_then_post() {
        // ResvSize 4000 + 2*1000 = 6000, over ResvMax 4088 by
        // 1912 bits. main_data_begin 100 bytes absorbs 800 bits
        // into the previous frame; the remaining 1112 drain
        // into this frame, landing exactly on ResvMax.
        let mut gfc = gfc_with_reservoir(4000, 4088);
        gfc.cfg.mode_gr = 2;
        gfc.l3_side.main_data_begin = 100;
        ResvFrameEnd(&mut gfc, 1000);
        assert_eq!(gfc.sv_enc.ResvSize, 4088);
        assert_eq!(gfc.l3_side.resvDrain_pre, 800);
        assert_eq!(gfc.l3_side.resvDrain_post, 1112);
        assert_eq!(gfc.l3_side.main_data_begin, 0);
    }
}
