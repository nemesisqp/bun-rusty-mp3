//! Port of `libmp3lame/encoder.c` (+ the `lame_encode_mp3_frame`
//! declaration in `encoder.h`): the per-frame encode pipeline —
//! psychoacoustic model, MDCT, MS/LR decision, quantization loop,
//! bitstream formatting. Copyright (c) 1999 Mark Taylor, 2000-2002
//! Takehiro Tominaga, 2000-2011 Robert Hegemann, 2001 Gabriel
//! Bouvigne, 2001 John Dahlstrom. LGPL-2.0-or-later, same as the C
//! source.
//!
//! FLAME modifications in this file (2026-12-04..2026-12-17, see
//! CHANGES.patch), all preserved:
//! - lookahead queueing: after the quantization loop, a frame held
//!   in FLAME's lookahead queue (`gfc.flame_skip_output`) returns 0
//!   without writing the bitstream; the queued frame is emitted by
//!   a later call through the quantizer's flush path.
//! - before `CBR_iteration_loop`, the LR and MS masking arrays and
//!   the per-granule MS energy ratio are published on `gfc`
//!   (`flame_masking_lr`/`flame_masking_ms`/`flame_ms_ener_ratio`)
//!   for the FLAME quantizer. C stores pointers to this frame's
//!   stack arrays; the Rust fields own copies, identical in value
//!   for the duration of the call.
//! - `mixed_block_flag` is set only on `SHORT_TYPE` granules (and
//!   only for MPEG-1 with `flame.mixed_blocks > 0`): on start/stop
//!   blocks the flag would ask decoders for windows the MDCT did
//!   not use.
//! - `choose_mode_ext` compares PE sums against the tunable
//!   `flame.ms_pe_ratio` instead of a fixed 1.00.
//!
//! Translation notes (PORTING.md: faithful first):
//! - C `static` functions stay private; names are identical to C.
//! - `float`/`double` choices and evaluation order are preserved:
//!   where C mixes a `FLOAT` with a `double` literal the arithmetic
//!   is done in `f64` and cast back, exactly as C promotes.
//! - C `assert` becomes `debug_assert!`, as in the sibling modules.
//! - The frame analyzer (`gfc.pinfo`) is outside this port's scope
//!   and `PlottingData` is opaque, so `copy_analysis_input` writes
//!   nothing and `copy_analysis_output` keeps only its observable
//!   side effects (`sv_qnt.masking_lower`, `set_frame_pinfo`),
//!   matching how the psymodel port skips plotting writes.
//! - Input buffers are slices; the C caller guarantees the
//!   `mfbuf` window spans the FFT/MDCT lookahead documented on
//!   [`lame_encode_mp3_frame`]. Indexing past a short slice panics
//!   where C would read out of bounds.

#![allow(non_snake_case)]

use crate::api::{LameErrorcodes, MpegMode, VbrMode};
use crate::bitstream::{copy_buffer, format_bitstream};
use crate::newmdct::mdct_sub48;
use crate::psymodel::L3psycho_anal_vbr;
use crate::quantize::{
    ABR_iteration_loop, CBR_iteration_loop, VBR_new_iteration_loop, VBR_old_iteration_loop,
};
use crate::quantize_pvt::set_frame_pinfo;
use crate::types::{
    sample_t, IiiPsyRatio, LameInternalFlags, Max, MpegChannelMode, BLKSIZE, FALSE, FFTOFFSET,
    FLOAT, SAMPLES_PER_GRANULE, SHORT_TYPE, SUBBAND_LOOKBACK, TRUE,
};
use crate::vbr_tag::AddVbrFrame;

/// Port of `adjust_ATH()` (encoder.c): scale the absolute
/// threshold of hearing to the loudness of the granule. A listener
/// turns a quiet passage up, so the threshold is lowered (by up to
/// about 32 dB) when the granule gets quieter. The response is
/// asymmetric: a rise takes effect after one frame's delay, a fall
/// happens gradually. Turning the adjustment off
/// (`use_adjust == 0`) pins `adjust_factor` at 1.0.
///
/// C dereferences `gfc->ATH` unconditionally; with no ATH allocated
/// (a state C would crash in) this returns without touching
/// anything.
fn adjust_ATH(gfc: &mut LameInternalFlags) {
    let cfg = gfc.cfg;
    let loudness_sq = gfc.ov_psy.loudness_sq;
    let ath = match gfc.ATH.as_deref_mut() {
        Some(ath) => ath,
        None => return,
    };

    if ath.use_adjust == 0 {
        ath.adjust_factor = 1.0; /* no adjustment */
        return;
    }

    /* loudness based on equal loudness curve; */
    /* use granule with maximum combined loudness */
    let mut max_pow: FLOAT = loudness_sq[0][0];
    let mut gr2_max: FLOAT = loudness_sq[1][0];
    if cfg.channels_out == 2 {
        max_pow += loudness_sq[0][1];
        gr2_max += loudness_sq[1][1];
    } else {
        max_pow += max_pow;
        gr2_max += gr2_max;
    }
    if cfg.mode_gr == 2 {
        max_pow = Max(max_pow, gr2_max);
    }
    max_pow *= 0.5; /* max_pow approaches 1.0 for full band noise */

    /* user tuning of ATH adjustment region */
    max_pow *= ath.aa_sensitivity_p;

    /* For an increase in approximate loudness, set ATH adjust to
     * adjust_limit immediately after a delay of one frame. For a
     * loudness decrease, reduce ATH adjust towards adjust_limit
     * gradually. max_pow is a loudness squared or a power. */
    if max_pow > 0.03125 {
        /* ((1 - 0.000625)/ 31.98) from curve below */
        if ath.adjust_factor >= 1.0 {
            ath.adjust_factor = 1.0;
        } else {
            /* preceding frame has lower ATH adjust; ascend only to
             * the preceding adjust_limit in case there is leading
             * low volume */
            if ath.adjust_factor < ath.adjust_limit {
                ath.adjust_factor = ath.adjust_limit;
            }
        }
        ath.adjust_limit = 1.0;
    } else {
        /* adjustment curve: about 32 dB maximum adjust (0.000625).
         * C computes in double (the literals are double) and
         * converts to FLOAT on assignment. */
        let adj_lim_new: FLOAT = (31.98 * max_pow as f64 + 0.000625) as FLOAT;
        if ath.adjust_factor >= adj_lim_new {
            /* descend gradually */
            ath.adjust_factor =
                (ath.adjust_factor as f64 * (adj_lim_new as f64 * 0.075 + 0.925)) as FLOAT;
            if ath.adjust_factor < adj_lim_new {
                /* stop descent */
                ath.adjust_factor = adj_lim_new;
            }
        } else {
            /* ascend */
            if ath.adjust_limit >= adj_lim_new {
                ath.adjust_factor = adj_lim_new;
            } else {
                /* preceding frame has lower ATH adjust; ascend
                 * only to the preceding adjust_limit */
                if ath.adjust_factor < ath.adjust_limit {
                    ath.adjust_factor = ath.adjust_limit;
                }
            }
        }
        ath.adjust_limit = adj_lim_new;
    }
}

/// Port of `updateStats()` (encoder.c): count bitrate indices,
/// mode extensions and block types in `gfc.ov_enc` for the
/// end-of-encode statistics. A mixed block counts as block type 4.
fn updateStats(gfc: &mut LameInternalFlags) {
    let cfg = gfc.cfg;
    /* Snapshot the block types first; C reads them through gfc
     * while writing ov_enc, the values are the same. */
    let mut block_type = [[0i32; 2]; 2];
    let mut mixed_block_flag = [[0i32; 2]; 2];
    for gr in 0..2 {
        for ch in 0..2 {
            block_type[gr][ch] = gfc.l3_side.tt[gr][ch].granule.block_type;
            mixed_block_flag[gr][ch] = gfc.l3_side.tt[gr][ch].granule.mixed_block_flag;
        }
    }

    let eov = &mut gfc.ov_enc;
    debug_assert!(0 <= eov.bitrate_index && eov.bitrate_index < 16);
    debug_assert!(0 <= eov.mode_ext && eov.mode_ext < 4);
    let bitrate_index = eov.bitrate_index as usize;
    let mode_ext = eov.mode_ext as usize;

    /* count bitrate indices */
    eov.bitrate_channelmode_hist[bitrate_index][4] += 1;
    eov.bitrate_channelmode_hist[15][4] += 1;

    /* count 'em for every mode extension in case of 2 channel
     * encoding */
    if cfg.channels_out == 2 {
        eov.bitrate_channelmode_hist[bitrate_index][mode_ext] += 1;
        eov.bitrate_channelmode_hist[15][mode_ext] += 1;
    }
    for gr in 0..cfg.mode_gr {
        for ch in 0..cfg.channels_out {
            let mut bt = block_type[gr as usize][ch as usize];
            if mixed_block_flag[gr as usize][ch as usize] != 0 {
                bt = 4;
            }
            eov.bitrate_blocktype_hist[bitrate_index][bt as usize] += 1;
            eov.bitrate_blocktype_hist[bitrate_index][5] += 1;
            eov.bitrate_blocktype_hist[15][bt as usize] += 1;
            eov.bitrate_blocktype_hist[15][5] += 1;
        }
    }
}

/// Port of `lame_encode_frame_init()` (encoder.c): on the first
/// frame, prime the MDCT/polyphase filterbank with a short block
/// of leading silence followed by the start of the input, so the
/// filterbank history matches the C encoder's.
fn lame_encode_frame_init(gfc: &mut LameInternalFlags, inbuf: &[&[sample_t]; 2]) {
    let cfg = gfc.cfg;

    if gfc.lame_encode_frame_init == 0 {
        let mut primebuff0 = [0.0 as sample_t; SUBBAND_LOOKBACK + 1152 + SAMPLES_PER_GRANULE];
        let mut primebuff1 = [0.0 as sample_t; SUBBAND_LOOKBACK + 1152 + SAMPLES_PER_GRANULE];
        let framesize = SAMPLES_PER_GRANULE as i32 * cfg.mode_gr;
        /* prime the MDCT/polyphase filterbank with a short block */
        gfc.lame_encode_frame_init = 1;
        let mut j = 0usize;
        for i in 0..SUBBAND_LOOKBACK as i32 + SAMPLES_PER_GRANULE as i32 * (1 + cfg.mode_gr) {
            if i < framesize {
                primebuff0[i as usize] = 0.0;
                if cfg.channels_out == 2 {
                    primebuff1[i as usize] = 0.0;
                }
            } else {
                primebuff0[i as usize] = inbuf[0][j];
                if cfg.channels_out == 2 {
                    primebuff1[i as usize] = inbuf[1][j];
                }
                j += 1;
            }
        }
        /* polyphase filtering / mdct */
        for gr in 0..cfg.mode_gr {
            for ch in 0..cfg.channels_out {
                gfc.l3_side.tt[gr as usize][ch as usize].granule.block_type = SHORT_TYPE;
            }
        }
        mdct_sub48(gfc, &primebuff0, &primebuff1);

        /* check if we have enough data for FFT */
        debug_assert!(gfc.sv_enc.mf_size >= (BLKSIZE as i32 + framesize - FFTOFFSET));
        /* check if we have enough data for polyphase filterbank */
        debug_assert!(gfc.sv_enc.mf_size >= (512 + framesize - 32));
    }
}

/// Port of `run_psymodel()` (encoder.c): run the psychoacoustic
/// model over the granules of a frame, set each granule's block
/// type (and FLAME's short-block-only `mixed_block_flag`), and in
/// joint stereo compute the side channel's share of the energy
/// into `ms_ener_ratio`.
///
/// The psy model has a 1 granule (576) delay that is compensated
/// by feeding it data starting `SAMPLES_PER_GRANULE - FFTOFFSET`
/// into the frame.
fn run_psymodel(
    gfc: &mut LameInternalFlags,
    inbuf: &[&[sample_t]; 2],
    masking_LR: &mut [[IiiPsyRatio; 2]; 2],
    masking_MS: &mut [[IiiPsyRatio; 2]; 2],
    pe: &mut [[FLOAT; 2]; 2],
    pe_MS: &mut [[FLOAT; 2]; 2],
    ms_ener_ratio: &mut [FLOAT; 2],
) {
    let cfg = gfc.cfg;
    let mut tot_ener = [[0.0 as FLOAT; 4]; 2];
    /* C leaves blocktype uninitialized if the psy model returns
     * early; zero (NORM_TYPE) is the defined stand-in. */
    let mut blocktype = [0i32; 2];

    for gr in 0..cfg.mode_gr {
        /* address of beginning of left & right granule; the second
         * channel stays an empty slice in mono, where C passes
         * NULL and the psy model never reads it */
        let offset =
            (SAMPLES_PER_GRANULE as i32 + gr * SAMPLES_PER_GRANULE as i32 - FFTOFFSET) as usize;
        let bufp: [&[sample_t]; 2] = [
            &inbuf[0][offset..],
            if cfg.channels_out == 2 {
                &inbuf[1][offset..]
            } else {
                &[]
            },
        ];
        L3psycho_anal_vbr(
            gfc,
            &bufp,
            gr,
            masking_LR,
            masking_MS,
            &mut pe[gr as usize],
            &mut pe_MS[gr as usize],
            &mut tot_ener[gr as usize],
            &mut blocktype,
        );

        if cfg.mode == MpegMode::JOINT_STEREO {
            ms_ener_ratio[gr as usize] = tot_ener[gr as usize][2] + tot_ener[gr as usize][3];
            if ms_ener_ratio[gr as usize] > 0.0 {
                ms_ener_ratio[gr as usize] = tot_ener[gr as usize][3] / ms_ener_ratio[gr as usize];
            }
        }

        /* block type flags */
        for ch in 0..cfg.channels_out {
            let cod_info = &mut gfc.l3_side.tt[gr as usize][ch as usize];
            cod_info.granule.block_type = blocktype[ch as usize];
            /* mixed blocks are short blocks with long-window low
             * subbands; on start and stop blocks the flag would ask
             * decoders for windows the MDCT did not use */
            cod_info.granule.mixed_block_flag = if cfg.version == 1
                && cfg.flame.mixed_blocks > 0
                && blocktype[ch as usize] == SHORT_TYPE
            {
                1
            } else {
                0
            };
        }
    }
}

/// Port of `choose_mode_ext()` (encoder.c): choose between
/// mid/side and left/right coding of a frame. Returns
/// `MPG_MD_MS_LR` or `MPG_MD_LR_LR` as the C `int` mode_ext.
///
/// M/S is chosen in joint stereo when the summed perceptual
/// entropy of M/S does not exceed `flame.ms_pe_ratio` (default
/// 1.00) times the L/R sum, and both channels share a block type
/// in the first and last granule.
fn choose_mode_ext(gfc: &LameInternalFlags, pe: &[[FLOAT; 2]; 2], pe_MS: &[[FLOAT; 2]; 2]) -> i32 {
    let cfg = gfc.cfg;
    let mut mode_ext = MpegChannelMode::MPG_MD_LR_LR as i32;

    if cfg.force_ms != 0 {
        mode_ext = MpegChannelMode::MPG_MD_MS_LR as i32;
    } else if cfg.mode == MpegMode::JOINT_STEREO {
        /* ms_ratio is scaled, for historical reasons, to look like
         * a ratio of side_channel / total: 0 = 100% mono, .5 = L &
         * R uncorrelated. [0] and [1] are the two granules in
         * MPEG-1; in MPEG-2 it's a faked averaging of the same
         * value. */
        let mut sum_pe_MS: FLOAT = 0.0;
        let mut sum_pe_LR: FLOAT = 0.0;
        for gr in 0..cfg.mode_gr {
            for ch in 0..cfg.channels_out {
                sum_pe_MS += pe_MS[gr as usize][ch as usize];
                sum_pe_LR += pe[gr as usize][ch as usize];
            }
        }

        /* based on PE: M/S coding would not use much more bits
         * than L/R */
        let pe_thr: FLOAT = if cfg.flame.ms_pe_ratio > 0.0 {
            cfg.flame.ms_pe_ratio
        } else {
            1.00
        };
        if sum_pe_MS <= pe_thr * sum_pe_LR {
            let gi0 = &gfc.l3_side.tt[0];
            let gi1 = &gfc.l3_side.tt[(cfg.mode_gr - 1) as usize];

            if gi0[0].granule.block_type == gi0[1].granule.block_type
                && gi1[0].granule.block_type == gi1[1].granule.block_type
            {
                mode_ext = MpegChannelMode::MPG_MD_MS_LR as i32;
            }
        }
    }
    mode_ext
}

/// Port of `copy_analysis_input()` (encoder.c): give the frame
/// analyzer what the model found in the frame. The analyzer is
/// outside this port's scope and `PlottingData` is opaque, so the
/// writes have nowhere to go; the function and its call site are
/// kept so the pipeline structure matches C.
fn copy_analysis_input(
    _gfc: &mut LameInternalFlags,
    _ms_ener_ratio: &[FLOAT; 2],
    _pe_use: &[[FLOAT; 2]; 2],
) {
}

/// Port of `smooth_pe()` (encoder.c): smooth the perceptual
/// entropy over the frames for CBR and ABR. A low-pass FIR runs
/// over the history of per-frame PE sums in `sv_enc.pefirbuf`,
/// and this frame's PE is scaled by the result.
fn smooth_pe(gfc: &mut LameInternalFlags, pe_use: &mut [[FLOAT; 2]; 2]) {
    /* C: static FLOAT const fircoef[9]; the products are computed
     * in double and converted to FLOAT, as here. */
    #[allow(non_upper_case_globals)]
    const fircoef: [FLOAT; 9] = [
        (-0.0207887 * 5.0) as FLOAT,
        (-0.0378413 * 5.0) as FLOAT,
        (-0.0432472 * 5.0) as FLOAT,
        (-0.031183 * 5.0) as FLOAT,
        (7.79609e-18 * 5.0) as FLOAT,
        (0.0467745 * 5.0) as FLOAT,
        (0.10091 * 5.0) as FLOAT,
        (0.151365 * 5.0) as FLOAT,
        (0.187098 * 5.0) as FLOAT,
    ];
    let cfg = gfc.cfg;

    for i in 0..18 {
        gfc.sv_enc.pefirbuf[i] = gfc.sv_enc.pefirbuf[i + 1];
    }

    let mut f: FLOAT = 0.0;
    for gr in 0..cfg.mode_gr {
        for ch in 0..cfg.channels_out {
            f += pe_use[gr as usize][ch as usize];
        }
    }
    gfc.sv_enc.pefirbuf[18] = f;

    f = gfc.sv_enc.pefirbuf[9];
    for i in 0..9 {
        f += (gfc.sv_enc.pefirbuf[i] + gfc.sv_enc.pefirbuf[18 - i]) * fircoef[i];
    }

    if f > 0.0 {
        f = (670 * 5 * cfg.mode_gr * cfg.channels_out) as FLOAT / f;
        for gr in 0..cfg.mode_gr {
            for ch in 0..cfg.channels_out {
                pe_use[gr as usize][ch as usize] *= f;
            }
        }
    }
}

/// Port of `copy_analysis_output()` (encoder.c): give the frame
/// analyzer the frame's input samples and noise. The analyzer
/// writes are skipped (opaque `PlottingData`); the observable
/// side effects are kept: `sv_qnt.masking_lower` is reset to 1.0
/// and `set_frame_pinfo` is called with the chosen masking.
fn copy_analysis_output(
    gfc: &mut LameInternalFlags,
    _inbuf: &[&[sample_t]; 2],
    masking: &[[IiiPsyRatio; 2]; 2],
) {
    gfc.sv_qnt.masking_lower = 1.0;

    set_frame_pinfo(gfc, masking);
}

/// Port of `lame_encode_mp3_frame()` (encoder.c, declared in
/// encoder.h): encode a single MP3 frame.
///
/// `inbuf_l`/`inbuf_r` are the per-channel PCM windows the C
/// caller passes from `mfbuf`: the frame's `mode_gr * 576`
/// samples plus the lookahead the psy FFT (up to
/// `BLKSIZE + framesize - FFTOFFSET` from the window start) and
/// the polyphase filterbank read. `inbuf_r` may be empty in mono.
/// `mp3buf` receives the finished frame bytes (the C size
/// argument is folded into the slice).
///
/// Returns the number of bytes written to `mp3buf`, 0 when FLAME
/// holds the frame in its lookahead queue (nothing written yet),
/// or `LAME_INTERNALERROR` (-13) on internal error.
pub fn lame_encode_mp3_frame(
    gfc: &mut LameInternalFlags,
    inbuf_l: &[sample_t],
    inbuf_r: &[sample_t],
    mp3buf: &mut [u8],
) -> i32 {
    let cfg = gfc.cfg;
    let mut masking_LR = [[IiiPsyRatio::default(); 2]; 2]; /* LR masking & energy */
    let mut masking_MS = [[IiiPsyRatio::default(); 2]; 2]; /* MS masking & energy */

    let mut ms_ener_ratio: [FLOAT; 2] = [0.5, 0.5];
    let mut pe: [[FLOAT; 2]; 2] = [[0.0, 0.0], [0.0, 0.0]];
    let mut pe_MS: [[FLOAT; 2]; 2] = [[0.0, 0.0], [0.0, 0.0]];

    let inbuf: [&[sample_t]; 2] = [inbuf_l, inbuf_r];

    if gfc.sv_enc.internal_error != 0 {
        return LameErrorcodes::LAME_INTERNALERROR as i32;
    }

    if gfc.lame_encode_frame_init == 0 {
        /* first run? */
        lame_encode_frame_init(gfc, &inbuf);
    }

    /********************** padding *****************************/
    /* padding method as described in "MPEG-Layer3 / Bitstream
     * Syntax and Decoding" by Martin Sieler, Ralph Sperschneider.
     * Note: there is no padding for the very first frame.
     * Robert Hegemann 2000-06-22 */
    gfc.ov_enc.padding = FALSE;
    gfc.sv_enc.slot_lag -= gfc.sv_enc.frac_SpF;
    if gfc.sv_enc.slot_lag < 0 {
        gfc.sv_enc.slot_lag += cfg.samplerate_out;
        gfc.ov_enc.padding = TRUE;
    }

    /****************************************
     *   Stage 1: psychoacoustic model       *
     ****************************************/

    run_psymodel(
        gfc,
        &inbuf,
        &mut masking_LR,
        &mut masking_MS,
        &mut pe,
        &mut pe_MS,
        &mut ms_ener_ratio,
    );

    /* auto-adjust of ATH, useful for low volume */
    adjust_ATH(gfc);

    /****************************************
     *   Stage 2: MDCT                       *
     ****************************************/

    /* polyphase filtering / mdct */
    mdct_sub48(gfc, inbuf[0], inbuf[1]);

    /****************************************
     *   Stage 3: MS/LR decision             *
     ****************************************/

    /* Here will be selected MS or LR coding of the 2 stereo
     * channels */
    gfc.ov_enc.mode_ext = choose_mode_ext(gfc, &pe, &pe_MS);

    /* bit and noise allocation */
    let (masking, pe_use): (&[[IiiPsyRatio; 2]; 2], &mut [[FLOAT; 2]; 2]) =
        if gfc.ov_enc.mode_ext == MpegChannelMode::MPG_MD_MS_LR as i32 {
            (&masking_MS, &mut pe_MS) /* use MS masking */
        } else {
            (&masking_LR, &mut pe) /* use LR masking */
        };

    /* copy data for MP3 frame analyzer */
    if cfg.analysis != 0 && gfc.pinfo.is_some() {
        copy_analysis_input(gfc, &ms_ener_ratio, pe_use);
    }

    /****************************************
     *   Stage 4: quantization loop          *
     ****************************************/

    if cfg.vbr == VbrMode::vbr_off || cfg.vbr == VbrMode::vbr_abr {
        smooth_pe(gfc, pe_use);
    }
    // VBR/ABR loops are typed-error stubs (PORTING.md exclusion);
    // surface the failure as an internal error instead of silently
    // emitting an unquantized frame.
    let vbr_result = match cfg.vbr {
        VbrMode::vbr_abr => ABR_iteration_loop(gfc, pe_use, &ms_ener_ratio, masking),
        VbrMode::vbr_rh => VBR_old_iteration_loop(gfc, pe_use, &ms_ener_ratio, masking),
        VbrMode::vbr_mt | VbrMode::vbr_mtrh => {
            VBR_new_iteration_loop(gfc, pe_use, &ms_ener_ratio, masking)
        }
        /* C default: and case vbr_off: (vbr_max_indicator is the
         * enum bound, never a real mode; C's default catches it) */
        VbrMode::vbr_off | VbrMode::vbr_max_indicator => {
            /* Publish both maskings and the MS energy ratio for the
             * FLAME quantizer (C stores pointers to the stack
             * arrays; these fields own copies). */
            match &mut gfc.flame_masking_ms {
                Some(slot) => **slot = masking_MS,
                slot @ None => *slot = Some(Box::new(masking_MS)),
            }
            match &mut gfc.flame_masking_lr {
                Some(slot) => **slot = masking_LR,
                slot @ None => *slot = Some(Box::new(masking_LR)),
            }
            gfc.flame_ms_ener_ratio.clear();
            gfc.flame_ms_ener_ratio.extend_from_slice(&ms_ener_ratio);
            CBR_iteration_loop(gfc, pe_use, &ms_ener_ratio, masking);
            Ok(())
        }
    };
    if vbr_result.is_err() {
        gfc.sv_enc.internal_error = 1;
    }
    if gfc.sv_enc.internal_error != 0 {
        return LameErrorcodes::LAME_INTERNALERROR as i32;
    }

    if gfc.flame_skip_output != 0 {
        /* FLAME lookahead: this frame waits in the queue */
        gfc.flame_skip_output = 0;
        return 0;
    }

    /****************************************
     *   Stage 5: bitstream formatting       *
     ****************************************/

    /* write the frame to the bitstream */
    if format_bitstream(gfc) != 0 {
        return LameErrorcodes::LAME_INTERNALERROR as i32;
    }

    /* copy mp3 bit buffer into array */
    let mp3count = copy_buffer(gfc, mp3buf, 1);

    if cfg.write_lame_tag != 0 {
        AddVbrFrame(gfc);
    }

    if cfg.analysis != 0 && gfc.pinfo.is_some() {
        copy_analysis_output(gfc, &inbuf, masking);
    }

    gfc.ov_enc.frame_number += 1;

    updateStats(gfc);

    mp3count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Ath;

    fn test_gfc() -> Box<LameInternalFlags> {
        Box::<LameInternalFlags>::default()
    }

    #[test]
    fn adjust_ath_disabled_pins_factor() {
        let mut gfc = test_gfc();
        gfc.ATH = Some(Box::new(Ath {
            use_adjust: 0,
            adjust_factor: 0.25,
            ..Ath::default()
        }));
        adjust_ATH(&mut gfc);
        assert_eq!(gfc.ATH.as_ref().map(|a| a.adjust_factor), Some(1.0));
    }

    #[test]
    fn adjust_ath_loud_rises_only_to_previous_limit() {
        let mut gfc = test_gfc();
        gfc.cfg.channels_out = 1;
        gfc.cfg.mode_gr = 2;
        gfc.ov_psy.loudness_sq = [[1.0, 0.0], [0.0, 0.0]];
        gfc.ATH = Some(Box::new(Ath {
            use_adjust: 1,
            aa_sensitivity_p: 1.0,
            adjust_factor: 0.5,
            adjust_limit: 0.8,
            ..Ath::default()
        }));
        adjust_ATH(&mut gfc);
        let ath = gfc.ATH.as_ref().expect("ATH set above");
        /* max_pow = (1+1)*0.5 = 1 > 0.03125: ascend to the
         * preceding limit, then the limit itself becomes 1. */
        assert_eq!(ath.adjust_factor, 0.8);
        assert_eq!(ath.adjust_limit, 1.0);
    }

    #[test]
    fn adjust_ath_quiet_descends_gradually() {
        let mut gfc = test_gfc();
        gfc.cfg.channels_out = 1;
        gfc.cfg.mode_gr = 2;
        gfc.ov_psy.loudness_sq = [[0.0, 0.0], [0.0, 0.0]];
        gfc.ATH = Some(Box::new(Ath {
            use_adjust: 1,
            aa_sensitivity_p: 1.0,
            adjust_factor: 1.0,
            adjust_limit: 1.0,
            ..Ath::default()
        }));
        adjust_ATH(&mut gfc);
        let ath = gfc.ATH.as_ref().expect("ATH set above");
        /* adj_lim_new = 0.000625; one gradual step:
         * 1.0 * (0.000625*0.075 + 0.925) in double, cast to f32. */
        let expected = (1.0f64 * (0.000625f32 as f64 * 0.075 + 0.925)) as FLOAT;
        assert_eq!(ath.adjust_factor, expected);
        assert_eq!(ath.adjust_limit, 0.000625f32);
    }

    #[test]
    fn choose_mode_ext_force_ms_and_lr_default() {
        let mut gfc = test_gfc();
        let pe = [[100.0, 100.0], [100.0, 100.0]];
        let pe_ms = [[1000.0, 1000.0], [1000.0, 1000.0]];
        gfc.cfg.force_ms = 1;
        assert_eq!(
            choose_mode_ext(&gfc, &pe, &pe_ms),
            MpegChannelMode::MPG_MD_MS_LR as i32
        );
        gfc.cfg.force_ms = 0;
        gfc.cfg.mode = MpegMode::STEREO;
        assert_eq!(
            choose_mode_ext(&gfc, &pe, &pe),
            MpegChannelMode::MPG_MD_LR_LR as i32
        );
    }

    #[test]
    fn choose_mode_ext_joint_stereo_pe_and_block_types() {
        let mut gfc = test_gfc();
        gfc.cfg.mode = MpegMode::JOINT_STEREO;
        gfc.cfg.mode_gr = 2;
        gfc.cfg.channels_out = 2;
        let pe = [[100.0, 100.0], [100.0, 100.0]];
        let pe_ms_low = [[90.0, 90.0], [90.0, 90.0]];
        let pe_ms_high = [[110.0, 110.0], [110.0, 110.0]];
        /* block types all NORM_TYPE (0) in both channels */
        assert_eq!(
            choose_mode_ext(&gfc, &pe, &pe_ms_low),
            MpegChannelMode::MPG_MD_MS_LR as i32
        );
        assert_eq!(
            choose_mode_ext(&gfc, &pe, &pe_ms_high),
            MpegChannelMode::MPG_MD_LR_LR as i32
        );
        /* FLAME ms_pe_ratio widens the threshold: 440 <= 1.2*400 */
        gfc.cfg.flame.ms_pe_ratio = 1.2;
        assert_eq!(
            choose_mode_ext(&gfc, &pe, &pe_ms_high),
            MpegChannelMode::MPG_MD_MS_LR as i32
        );
        gfc.cfg.flame.ms_pe_ratio = 0.0;
        /* mismatched block types in granule 0 block M/S */
        gfc.l3_side.tt[0][1].granule.block_type = SHORT_TYPE;
        assert_eq!(
            choose_mode_ext(&gfc, &pe, &pe_ms_low),
            MpegChannelMode::MPG_MD_LR_LR as i32
        );
    }

    #[test]
    fn smooth_pe_scales_by_fir_history() {
        let mut gfc = test_gfc();
        gfc.cfg.mode_gr = 2;
        gfc.cfg.channels_out = 1;
        gfc.sv_enc.pefirbuf = [1000.0; 19];
        let mut pe_use = [[100.0, 0.0], [100.0, 0.0]];
        smooth_pe(&mut gfc, &mut pe_use);
        /* history shifted, this frame's sum (200) appended */
        assert_eq!(gfc.sv_enc.pefirbuf[18], 200.0);
        /* FIR output is positive and below the 670*5*2*1 target,
         * so PE is scaled up, equally for both granules */
        assert!(pe_use[0][0] > 100.0);
        assert_eq!(pe_use[0][0], pe_use[1][0]);
    }

    #[test]
    fn smooth_pe_leaves_pe_when_fir_not_positive() {
        let mut gfc = test_gfc();
        gfc.cfg.mode_gr = 2;
        gfc.cfg.channels_out = 1;
        gfc.sv_enc.pefirbuf = [0.0; 19];
        let mut pe_use = [[100.0, 0.0], [100.0, 0.0]];
        smooth_pe(&mut gfc, &mut pe_use);
        assert_eq!(pe_use, [[100.0, 0.0], [100.0, 0.0]]);
        assert_eq!(gfc.sv_enc.pefirbuf[18], 200.0);
    }

    #[test]
    fn update_stats_counts_histograms() {
        let mut gfc = test_gfc();
        gfc.cfg.mode_gr = 2;
        gfc.cfg.channels_out = 2;
        gfc.ov_enc.bitrate_index = 9;
        gfc.ov_enc.mode_ext = MpegChannelMode::MPG_MD_MS_LR as i32;
        gfc.l3_side.tt[0][0].granule.block_type = SHORT_TYPE;
        gfc.l3_side.tt[0][0].granule.mixed_block_flag = 1;
        updateStats(&mut gfc);
        let eov = &gfc.ov_enc;
        assert_eq!(eov.bitrate_channelmode_hist[9][4], 1);
        assert_eq!(eov.bitrate_channelmode_hist[15][4], 1);
        assert_eq!(eov.bitrate_channelmode_hist[9][2], 1);
        assert_eq!(eov.bitrate_channelmode_hist[15][2], 1);
        /* 4 granule-channels counted; the mixed one as type 4 */
        assert_eq!(eov.bitrate_blocktype_hist[9][5], 4);
        assert_eq!(eov.bitrate_blocktype_hist[15][5], 4);
        assert_eq!(eov.bitrate_blocktype_hist[9][4], 1);
        assert_eq!(eov.bitrate_blocktype_hist[9][0], 3);
    }

    #[test]
    fn encode_frame_internal_error_short_circuits() {
        let mut gfc = test_gfc();
        gfc.sv_enc.internal_error = 1;
        let inbuf = [0.0 as sample_t; 2048];
        let mut mp3buf = [0u8; 1024];
        let n = lame_encode_mp3_frame(&mut gfc, &inbuf, &inbuf, &mut mp3buf);
        assert_eq!(n, LameErrorcodes::LAME_INTERNALERROR as i32);
    }
}
