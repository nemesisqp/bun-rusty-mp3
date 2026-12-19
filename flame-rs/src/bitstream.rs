//! Port of `libmp3lame/bitstream.c` (+ declarations in
//! `bitstream.h`): MP3 frame header/side-information formatting,
//! the bit writer with delayed header insertion, Huffman main-data
//! writing, ancillary draining, flushing and copying finished
//! bytes out of the internal buffer.
//! Copyright (c) 1999-2000 Mark Taylor, (c) 1999-2002 Takehiro
//! Tominaga; FLAME modifications 2026-12-16 (fast multi-byte
//! `putbits` path and 64-bit buffered Huffman bit writing in
//! `Huffmancode()` and `huffman_coder_count1()`). LGPL-2.0-or-later,
//! same as the C source.
//!
//! Translation notes (PORTING.md: faithful first):
//! - Function names are identical to C, including the mixed-case
//!   ones (`Huffmancode`, `CRC_writeheader`, `encodeSideInfo2`,
//!   `writeMainData`, ...). C `static` functions stay private.
//! - Integer widths and shifts are preserved exactly; this file
//!   decides the output bytes, so every truncation the C code
//!   performs (assignment to `unsigned char`, `(int)` casts of
//!   shifted values, 32-bit unsigned wraparound in `CRC_update`)
//!   is reproduced with an explicit cast or `wrapping_shl`.
//! - C `assert` becomes `debug_assert!`, as in the sibling
//!   modules. Indexing that C left unchecked panics on the same
//!   invalid state instead of reading/writing out of bounds.
//! - C pointer+size pairs become slices (`copy_buffer`,
//!   `CRC_writeheader`); the size argument is folded into the
//!   slice, so callers pass `&mut buffer[..size]`. A NULL buffer
//!   is an empty slice and takes the same `-1` path.
//! - `do_gain_analysis` is the no-decoder build: the reference
//!   build has no `HAVE_MPG123` (decoder excluded, PORTING.md),
//!   so the C body reduces to returning `minimum`. ReplayGain /
//!   peak analysis of the finished stream therefore does not
//!   happen here, exactly as in that build.
//! - `ERRORF` becomes `crate::util::lame_errorf` with a
//!   preformatted message (the callback type is `fn(&str)`).

#![allow(non_snake_case)]

use crate::api::{BufferConstraint, LameErrorcodes};
use crate::tables::{bitrate_table, ht, resolve_huffman_table};
use crate::takehiro::{slen1_tab, slen2_tab};
use crate::types::{
    GrInfo, LameInternalFlags, Max, Min, SessionConfig, BUFFER_SIZE, CRC16_POLYNOMIAL,
    MAX_FREE_FORMAT_KBPS, MAX_HEADER_BUF, NORM_TYPE, REGION0_COUNT_LIMIT, REGION1_COUNT_LIMIT,
    SAMPLES_PER_GRANULE, SCALEFAC_SCFSI, SHORT_TYPE,
};
use crate::util::lame_errorf;
use crate::vbr_tag::UpdateMusicCRC;
use crate::version::get_lame_short_version;

/// Port of `MAX_LENGTH` (bitstream.c): unsigned int is at least
/// this large; bit manipulation stays below `MAX_LENGTH - 2`.
const MAX_LENGTH: i32 = 32;

/// Port of `calcFrameLength()` (bitstream.c): frame length in
/// bits for `kbps` with `pad` padding slots. The integer division
/// truncates exactly as in C.
fn calcFrameLength(cfg: &SessionConfig, kbps: i32, pad: i32) -> i32 {
    8 * ((cfg.version + 1) * 72000 * kbps / cfg.samplerate_out + pad)
}

/// Port of `getframebits()` (bitstream.c): bits per Layer III
/// frame, from the frame's bitrate index (or the average bitrate
/// in free format) and the current padding toggle.
pub fn getframebits(gfc: &LameInternalFlags) -> i32 {
    let cfg = &gfc.cfg;
    let eov = &gfc.ov_enc;

    /* get bitrate in kbps [?] */
    let bit_rate = if eov.bitrate_index != 0 {
        bitrate_table[cfg.version as usize][eov.bitrate_index as usize]
    } else {
        cfg.avg_bitrate
    };
    /*assert(bit_rate <= 550); */
    debug_assert!((8..=MAX_FREE_FORMAT_KBPS).contains(&bit_rate));

    /* main encoding routine toggles padding on and off */
    /* one Layer3 Slot consists of 8 bits */
    calcFrameLength(cfg, bit_rate, eov.padding)
}

/// Port of `get_max_frame_buffer_size_by_constraint()`
/// (bitstream.c): the largest frame buffer, in bits, a decoder
/// must have under `constraint` (a `BufferConstraint` value,
/// passed as `int` as in C; `strict_ISO` feeds it directly).
pub fn get_max_frame_buffer_size_by_constraint(cfg: &SessionConfig, constraint: i32) -> i32 {
    if cfg.free_format != 0 && cfg.avg_bitrate > 320 {
        /* in freeformat the buffer is constant */
        if constraint == BufferConstraint::MDB_STRICT_ISO as i32 {
            calcFrameLength(cfg, cfg.avg_bitrate, 0)
        } else {
            /* maximum allowed bits per granule are 7680 */
            7680 * (cfg.version + 1)
        }
    } else {
        let max_kbps = if cfg.samplerate_out < 16000 {
            bitrate_table[cfg.version as usize][8] /* default: allow 64 kbps (MPEG-2.5) */
        } else {
            bitrate_table[cfg.version as usize][14]
        };
        match constraint {
            x if x == BufferConstraint::MDB_STRICT_ISO as i32 => calcFrameLength(cfg, max_kbps, 0),
            x if x == BufferConstraint::MDB_MAXIMUM as i32 => 7680 * (cfg.version + 1),
            _ => {
                /* MDB_DEFAULT and anything else, as the C switch's
                 * default case. Bouvigne suggests this more lax
                 * interpretation of the ISO doc instead of using
                 * 8*960. All mp3 decoders should have enough buffer
                 * to handle this value: size of a 320kbps 32kHz
                 * frame */
                8 * 1440
            }
        }
    }
}

/// Port of `putheader_bits()` (bitstream.c): copy the next queued
/// frame header + side information into the bit stream at the
/// current byte position.
fn putheader_bits(gfc: &mut LameInternalFlags) {
    let sideinfo_len = gfc.cfg.sideinfo_len;
    let w_ptr = gfc.sv_enc.w_ptr;
    /* Copy out first: header queue and bit buffer are both fields
     * of `gfc`, and the C memcpy has the same no-overlap shape. */
    let header_buf = gfc.sv_enc.header[w_ptr as usize].buf;
    let byte_idx = gfc.bs.buf_byte_idx;
    gfc.bs.buf[byte_idx as usize..(byte_idx + sideinfo_len) as usize]
        .copy_from_slice(&header_buf[..sideinfo_len as usize]);
    gfc.bs.buf_byte_idx += sideinfo_len;
    gfc.bs.totbit += sideinfo_len * 8;
    gfc.sv_enc.w_ptr = (w_ptr + 1) & (MAX_HEADER_BUF as i32 - 1);
}

/// Port of `putbits_check()` (bitstream.c): write the low `j`
/// bits of `val` into the bit stream. With `check_header`
/// non-zero, the next queued frame header and side information
/// are put into the stream when the stream reaches the position
/// that is due for them.
///
/// Callers pass `val` already masked to `j` bits, as in C: the
/// fast path ORs shifted forms of the whole value, so stray high
/// bits would land in already-written positions.
fn putbits_check(gfc: &mut LameInternalFlags, val: i32, mut j: i32, check_header: i32) {
    let mut bit_idx = gfc.bs.buf_bit_idx;

    debug_assert!(j < MAX_LENGTH - 2);

    if j <= 0 {
        return;
    }

    if j <= bit_idx {
        bit_idx -= j;
        gfc.bs.buf_bit_idx = bit_idx;
        let byte_idx = gfc.bs.buf_byte_idx as usize;
        gfc.bs.buf[byte_idx] |= ((val as u32) << bit_idx) as u8;
        gfc.bs.totbit += j;
        return;
    }

    /* Fast multi-byte path when no header boundary falls inside
     * these j bits (>99% of calls) */
    if check_header == 0
        || gfc.bs.totbit + j < gfc.sv_enc.header[gfc.sv_enc.w_ptr as usize].write_timing
    {
        let uval = val as u32;
        let mut idx = gfc.bs.buf_byte_idx;
        let mut rem = j;
        gfc.bs.totbit += j;
        if bit_idx > 0 {
            rem -= bit_idx;
            gfc.bs.buf[idx as usize] |= (uval >> rem) as u8;
        }
        while rem > 8 {
            rem -= 8;
            idx += 1;
            gfc.bs.buf[idx as usize] = (uval >> rem) as u8;
        }
        bit_idx = 8 - rem;
        idx += 1;
        gfc.bs.buf[idx as usize] = (uval << bit_idx) as u8;
        gfc.bs.buf_byte_idx = idx;
        gfc.bs.buf_bit_idx = bit_idx;
        return;
    }

    while j > 0 {
        if gfc.bs.buf_bit_idx == 0 {
            gfc.bs.buf_bit_idx = 8;
            gfc.bs.buf_byte_idx += 1;
            debug_assert!(gfc.bs.buf_byte_idx < BUFFER_SIZE as i32);
            if check_header != 0 {
                let write_timing = gfc.sv_enc.header[gfc.sv_enc.w_ptr as usize].write_timing;
                debug_assert!(write_timing >= gfc.bs.totbit);
                if write_timing == gfc.bs.totbit {
                    putheader_bits(gfc);
                }
            }
            let byte_idx = gfc.bs.buf_byte_idx as usize;
            gfc.bs.buf[byte_idx] = 0;
        }

        let k = Min(j, gfc.bs.buf_bit_idx);
        j -= k;

        gfc.bs.buf_bit_idx -= k;

        debug_assert!(j < MAX_LENGTH); /* 32 too large on 32 bit machines */
        debug_assert!(gfc.bs.buf_bit_idx < MAX_LENGTH);

        /* (val >> j) can carry the sign bit; shift it as unsigned
         * so positioning it into the byte is defined. Only the
         * low 8 bits are kept. */
        let byte_idx = gfc.bs.buf_byte_idx as usize;
        gfc.bs.buf[byte_idx] |= (((val >> j) as u32) << gfc.bs.buf_bit_idx) as u8;
        gfc.bs.totbit += k;
    }
}

/// Port of `putbits2()` (bitstream.c): write `j` bits into the
/// bit stream, inserting queued headers when due.
fn putbits2(gfc: &mut LameInternalFlags, val: i32, j: i32) {
    putbits_check(gfc, val, j, 1);
}

/// Port of `putbits_u32()` (bitstream.c): fast 1..32-bit writer
/// using a single header-timing check when no header boundary is
/// crossed; splits into two `putbits2` calls otherwise.
fn putbits_u32(gfc: &mut LameInternalFlags, uval: u32, j: i32) {
    if j <= 0 {
        return;
    }
    if gfc.bs.totbit + j < gfc.sv_enc.header[gfc.sv_enc.w_ptr as usize].write_timing {
        let mut bit_idx = gfc.bs.buf_bit_idx;
        let mut idx = gfc.bs.buf_byte_idx;
        let mut rem = j;
        gfc.bs.totbit += j;
        if rem <= bit_idx {
            bit_idx -= rem;
            gfc.bs.buf[idx as usize] |= (uval << bit_idx) as u8;
            gfc.bs.buf_bit_idx = bit_idx;
            return;
        }
        if bit_idx > 0 {
            rem -= bit_idx;
            gfc.bs.buf[idx as usize] |= (uval >> rem) as u8;
        }
        while rem > 8 {
            rem -= 8;
            idx += 1;
            gfc.bs.buf[idx as usize] = (uval >> rem) as u8;
        }
        bit_idx = 8 - rem;
        idx += 1;
        gfc.bs.buf[idx as usize] = (uval << bit_idx) as u8;
        gfc.bs.buf_byte_idx = idx;
        gfc.bs.buf_bit_idx = bit_idx;
        return;
    }
    if j > 16 {
        putbits2(gfc, (uval >> 16) as i32, j - 16);
        putbits2(gfc, (uval & 0xFFFF) as i32, 16);
    } else {
        putbits2(gfc, uval as i32, j);
    }
}

/// Port of `putbits_noheaders()` (bitstream.c): write `j` bits
/// into the bit stream, ignoring frame headers.
fn putbits_noheaders(gfc: &mut LameInternalFlags, val: i32, j: i32) {
    putbits_check(gfc, val, j, 0);
}

/// Port of `drain_into_ancillary()` (bitstream.c): stuff
/// `remainingBits` of ancillary data ("LAME" + version string,
/// then alternating ancillary-flag bits) into the stream.
///
/// Some combinations of bitrate, Fs, and stereo make it
/// impossible to stuff out a frame using just main_data, due to
/// the limited number of bits to indicate main_data_length. In
/// these situations, we put stuffing bits into the ancillary
/// data...
fn drain_into_ancillary(gfc: &mut LameInternalFlags, mut remainingBits: i32) {
    debug_assert!(remainingBits >= 0);

    if remainingBits >= 8 {
        putbits2(gfc, 0x4c, 8);
        remainingBits -= 8;
    }
    if remainingBits >= 8 {
        putbits2(gfc, 0x41, 8);
        remainingBits -= 8;
    }
    if remainingBits >= 8 {
        putbits2(gfc, 0x4d, 8);
        remainingBits -= 8;
    }
    if remainingBits >= 8 {
        putbits2(gfc, 0x45, 8);
        remainingBits -= 8;
    }

    if remainingBits >= 32 {
        let version = get_lame_short_version();
        for &byte in version.as_bytes() {
            if remainingBits < 8 {
                break;
            }
            remainingBits -= 8;
            putbits2(gfc, i32::from(byte), 8);
        }
    }

    while remainingBits >= 1 {
        remainingBits -= 1;
        let ancillary_flag = gfc.sv_enc.ancillary_flag;
        putbits2(gfc, ancillary_flag, 1);
        /* C: ancillary_flag ^= !cfg->disable_reservoir */
        gfc.sv_enc.ancillary_flag ^= i32::from(gfc.cfg.disable_reservoir == 0);
    }

    debug_assert!(remainingBits == 0);
}

/// Port of `writeheader()` (bitstream.c): write `j` bits of
/// `val` into the header currently being built
/// (`header[h_ptr]`, at bit position `ptr`).
fn writeheader(gfc: &mut LameInternalFlags, val: i32, mut j: i32) {
    let h_ptr = gfc.sv_enc.h_ptr as usize;
    let mut ptr = gfc.sv_enc.header[h_ptr].ptr;

    while j > 0 {
        let k = Min(j, 8 - (ptr & 7));
        j -= k;
        debug_assert!(j < MAX_LENGTH); /* >> 32  too large for 32 bit machines */
        gfc.sv_enc.header[h_ptr].buf[(ptr >> 3) as usize] |=
            (((val >> j) as u32) << (8 - (ptr & 7) - k)) as u8;
        ptr += k;
    }
    gfc.sv_enc.header[h_ptr].ptr = ptr;
}

/// Port of `CRC_update()` (bitstream.c): shift one byte through
/// the running CRC-16 (polynomial `CRC16_POLYNOMIAL`).
fn CRC_update(value: i32, crc: i32) -> i32 {
    /* Shift the running CRC and the data through unsigned locals:
     * crc grows past bit 30 here, so the signed <<= 1 was a shift
     * into/of the sign bit. The tested bits (0x10000) and the
     * polynomial XOR are unchanged, so the CRC is identical.
     * `wrapping_shl` reproduces the C unsigned wraparound. */
    let mut uv = (value as u32) << 8;
    let mut uc = crc as u32;
    for _ in 0..8 {
        uv = uv.wrapping_shl(1);
        uc = uc.wrapping_shl(1);

        if (uc ^ uv) & 0x10000 != 0 {
            uc ^= CRC16_POLYNOMIAL as u32;
        }
    }
    uc as i32
}

/// Port of `CRC_writeheader()` (bitstream.c): compute the
/// error-protection CRC over header bytes 2-3 and the side
/// information (bytes 6..`sideinfo_len`), and store it in header
/// bytes 4-5.
pub fn CRC_writeheader(gfc: &LameInternalFlags, header: &mut [u8]) {
    let cfg = &gfc.cfg;
    let mut crc = 0xffff; /* (jo) init crc16 for error_protection */

    crc = CRC_update(i32::from(header[2]), crc);
    crc = CRC_update(i32::from(header[3]), crc);
    for i in 6..cfg.sideinfo_len {
        crc = CRC_update(i32::from(header[i as usize]), crc);
    }

    header[4] = (crc >> 8) as u8;
    header[5] = (crc & 255) as u8;
}

/// Port of `mpeg_header_word()` (bitstream.c): the 32 bits of an
/// MP3 frame header, from the frame sync to the emphasis. The
/// first byte is in the highest 8 bits.
pub fn mpeg_header_word(
    cfg: &SessionConfig,
    bitrate_index: i32,
    padding: i32,
    mode_ext: i32,
) -> u32 {
    let mut w: u32 = 0x7ff; /* the 11 bits of the frame sync */

    /* C HEADER_FIELD(n, v) macro: append the low n bits of v. */
    fn header_field(w: u32, n: u32, v: i32) -> u32 {
        (w << n) | ((v as u32) & !(!0u32 << n))
    }

    /* 0 for MPEG-2.5 */
    w = header_field(w, 1, i32::from(cfg.samplerate_out >= 16000));
    w = header_field(w, 1, cfg.version);
    w = header_field(w, 2, 4 - 3); /* layer III */
    w = header_field(w, 1, i32::from(cfg.error_protection == 0));
    w = header_field(w, 4, bitrate_index);
    w = header_field(w, 2, cfg.samplerate_index);
    w = header_field(w, 1, padding);
    w = header_field(w, 1, cfg.extension);
    w = header_field(w, 2, cfg.mode as i32);
    w = header_field(w, 2, mode_ext);
    w = header_field(w, 1, cfg.copyright);
    w = header_field(w, 1, cfg.original);
    w = header_field(w, 2, cfg.emphasis);
    w
}

/// Port of `write_granule_side_info()` (bitstream.c): write the
/// side information of one granule of one channel. `sfc_bits` is
/// the width of scalefac_compress (4 in MPEG-1, 9 in MPEG-2 and
/// MPEG-2.5); `has_preflag` is non-zero for MPEG-1, the only
/// version that has the preflag field.
fn write_granule_side_info(
    gfc: &mut LameInternalFlags,
    gi: &GrInfo,
    sfc_bits: i32,
    has_preflag: i32,
) {
    writeheader(gfc, gi.huffman.part2_3_length + gi.quant.part2_length, 12);
    writeheader(gfc, gi.huffman.big_values / 2, 9);
    writeheader(gfc, gi.quant.global_gain, 8);
    writeheader(gfc, gi.quant.scalefac_compress, sfc_bits);

    if gi.granule.block_type != NORM_TYPE {
        writeheader(gfc, 1, 1); /* window_switching_flag */
        writeheader(gfc, gi.granule.block_type, 2);
        writeheader(gfc, gi.granule.mixed_block_flag, 1);

        writeheader(
            gfc,
            resolve_huffman_table(gi.huffman.table_select[0] as u32) as i32,
            5,
        );
        writeheader(
            gfc,
            resolve_huffman_table(gi.huffman.table_select[1] as u32) as i32,
            5,
        );

        writeheader(gfc, gi.quant.subblock_gain[0], 3);
        writeheader(gfc, gi.quant.subblock_gain[1], 3);
        writeheader(gfc, gi.quant.subblock_gain[2], 3);
    } else {
        writeheader(gfc, 0, 1); /* window_switching_flag */
        writeheader(
            gfc,
            resolve_huffman_table(gi.huffman.table_select[0] as u32) as i32,
            5,
        );
        writeheader(
            gfc,
            resolve_huffman_table(gi.huffman.table_select[1] as u32) as i32,
            5,
        );
        writeheader(
            gfc,
            resolve_huffman_table(gi.huffman.table_select[2] as u32) as i32,
            5,
        );

        debug_assert!(
            0 <= gi.huffman.region0_count && gi.huffman.region0_count < REGION0_COUNT_LIMIT
        );
        debug_assert!(
            0 <= gi.huffman.region1_count && gi.huffman.region1_count < REGION1_COUNT_LIMIT
        );
        writeheader(gfc, gi.huffman.region0_count, 4);
        writeheader(gfc, gi.huffman.region1_count, 3);
    }
    if has_preflag != 0 {
        writeheader(gfc, gi.quant.preflag, 1);
    }
    writeheader(gfc, gi.quant.scalefac_scale, 1);
    writeheader(gfc, gi.huffman.count1table_select, 1);
}

/// Port of `encodeSideInfo2()` (bitstream.c): build the frame
/// header + side information for the frame just quantized and
/// queue it for insertion at its stream position, one frame
/// (`bitsPerFrame`) after the previous header.
fn encodeSideInfo2(gfc: &mut LameInternalFlags, bitsPerFrame: i32) {
    let sideinfo_len = gfc.cfg.sideinfo_len;
    let h_ptr = gfc.sv_enc.h_ptr as usize;
    gfc.sv_enc.header[h_ptr].ptr = 0;
    for i in 0..sideinfo_len {
        gfc.sv_enc.header[h_ptr].buf[i as usize] = 0;
    }
    {
        let h = mpeg_header_word(
            &gfc.cfg,
            gfc.ov_enc.bitrate_index,
            gfc.ov_enc.padding,
            gfc.ov_enc.mode_ext,
        );
        writeheader(gfc, (h >> 16) as i32, 16);
        writeheader(gfc, (h & 0xffff) as i32, 16);
    }
    if gfc.cfg.error_protection != 0 {
        writeheader(gfc, 0, 16); /* dummy */
    }

    if gfc.cfg.version == 1 {
        /* MPEG1 */
        debug_assert!(gfc.l3_side.main_data_begin >= 0);
        writeheader(gfc, gfc.l3_side.main_data_begin, 9);

        if gfc.cfg.channels_out == 2 {
            writeheader(gfc, gfc.l3_side.private_bits, 3);
        } else {
            writeheader(gfc, gfc.l3_side.private_bits, 5);
        }

        for ch in 0..gfc.cfg.channels_out {
            for band in 0..4 {
                let scfsi = gfc.l3_side.scfsi[ch as usize][band];
                writeheader(gfc, scfsi, 1);
            }
        }

        for gr in 0..2 {
            for ch in 0..gfc.cfg.channels_out {
                /* GrInfo is Copy; copying it out lets writeheader
                 * borrow `gfc` mutably, as the C pointer aliasing
                 * did. */
                let gi = gfc.l3_side.tt[gr][ch as usize];
                write_granule_side_info(gfc, &gi, 4, 1);
            }
        }
    } else {
        /* MPEG2 */
        debug_assert!(gfc.l3_side.main_data_begin >= 0);
        writeheader(gfc, gfc.l3_side.main_data_begin, 8);
        let channels_out = gfc.cfg.channels_out;
        writeheader(gfc, gfc.l3_side.private_bits, channels_out);

        let gr = 0;
        for ch in 0..gfc.cfg.channels_out {
            let gi = gfc.l3_side.tt[gr][ch as usize];
            write_granule_side_info(gfc, &gi, 9, 0);
        }
    }

    if gfc.cfg.error_protection != 0 {
        /* (jo) error_protection: add crc16 information to header */
        let h_ptr = gfc.sv_enc.h_ptr as usize;
        let mut header_buf = gfc.sv_enc.header[h_ptr].buf;
        CRC_writeheader(gfc, &mut header_buf);
        gfc.sv_enc.header[h_ptr].buf = header_buf;
    }

    {
        let old = gfc.sv_enc.h_ptr;
        debug_assert!(gfc.sv_enc.header[old as usize].ptr == sideinfo_len * 8);

        gfc.sv_enc.h_ptr = (old + 1) & (MAX_HEADER_BUF as i32 - 1);
        let h_ptr = gfc.sv_enc.h_ptr;
        gfc.sv_enc.header[h_ptr as usize].write_timing =
            gfc.sv_enc.header[old as usize].write_timing + bitsPerFrame;

        if gfc.sv_enc.h_ptr == gfc.sv_enc.w_ptr {
            /* yikes! we are out of header buffer space */
            lame_errorf(
                Some(gfc),
                "Error: MAX_HEADER_BUF too small in bitstream.c \n",
            );
        }
    }
}

/// Port of `huffman_coder_count1()` (bitstream.c): write the
/// count1 region (quadruples of -1/0/1 values) of one granule;
/// returns the number of bits written. FLAME's 64-bit buffered
/// writer: codewords accumulate in `acc` and flush 32 bits at a
/// time through `putbits_u32`.
fn huffman_coder_count1(gfc: &mut LameInternalFlags, gi: &GrInfo) -> i32 {
    /* Write count1 area */
    let h = &ht[(gi.huffman.count1table_select + 32) as usize];
    let mut bits = 0;
    let mut nacc = 0;
    let mut acc: u64 = 0;

    let mut ix = gi.huffman.big_values as usize;
    let mut xr = gi.huffman.big_values as usize;
    debug_assert!(gi.huffman.count1table_select < 2);

    let mut i = (gi.huffman.count1 - gi.huffman.big_values) / 4;
    while i > 0 {
        i -= 1;
        let mut huffbits = 0;
        let mut p = 0;

        let v = gi.quant.l3_enc[ix];
        if v != 0 {
            p += 8;
            if gi.granule.xr[xr] < 0.0 {
                huffbits += 1;
            }
            debug_assert!(v <= 1);
        }

        let v = gi.quant.l3_enc[ix + 1];
        if v != 0 {
            p += 4;
            huffbits *= 2;
            if gi.granule.xr[xr + 1] < 0.0 {
                huffbits += 1;
            }
            debug_assert!(v <= 1);
        }

        let v = gi.quant.l3_enc[ix + 2];
        if v != 0 {
            p += 2;
            huffbits *= 2;
            if gi.granule.xr[xr + 2] < 0.0 {
                huffbits += 1;
            }
            debug_assert!(v <= 1);
        }

        let v = gi.quant.l3_enc[ix + 3];
        if v != 0 {
            p += 1;
            huffbits *= 2;
            if gi.granule.xr[xr + 3] < 0.0 {
                huffbits += 1;
            }
            debug_assert!(v <= 1);
        }

        ix += 4;
        xr += 4;
        let len = i32::from(h.hlen[p]);
        acc = (acc << len) | u64::from((huffbits + i32::from(h.table[p])) as u32);
        nacc += len;
        bits += len;
        if nacc >= 32 {
            nacc -= 32;
            putbits_u32(gfc, (acc >> nacc) as u32, 32);
            acc &= (1u64 << nacc) - 1;
        }
    }
    if nacc > 0 {
        putbits_u32(gfc, acc as u32, nacc);
    }
    bits
}

/// Port of `Huffmancode()` (bitstream.c): Huffman-code the
/// quantized values `l3_enc[start..end]` (in pairs) with table
/// `table_select`; returns the number of bits written.
/// Implements the pseudocode of page 98 of the IS. FLAME's
/// 64-bit buffered writer, as in `huffman_coder_count1`.
///
/// The C locals `cbits` (`int16_t`) and `xbits` (`uint16_t`) are
/// widened to `i32` here; the debug asserts keep them in the
/// range where the C widths held the same values.
fn Huffmancode(
    gfc: &mut LameInternalFlags,
    table_select: u32,
    start: i32,
    end: i32,
    gi: &GrInfo,
) -> i32 {
    let tableindex = resolve_huffman_table(table_select);
    let h = &ht[tableindex as usize];
    let linbits = h.xlen;
    let mut bits = 0;
    let mut nacc = 0;
    let mut acc: u64 = 0;

    debug_assert!(tableindex < 32);
    if tableindex == 0 {
        return bits;
    }

    let mut i = start;
    while i < end {
        let mut cbits: i32 = 0;
        let mut xbits: i32 = 0;
        let mut xlen = h.xlen;
        let mut ext: u32 = 0;
        let mut x1 = gi.quant.l3_enc[i as usize] as u32;
        let mut x2 = gi.quant.l3_enc[(i + 1) as usize] as u32;

        debug_assert!(gi.quant.l3_enc[i as usize] >= 0);
        debug_assert!(gi.quant.l3_enc[(i + 1) as usize] >= 0);

        if x1 != 0 {
            if gi.granule.xr[i as usize] < 0.0 {
                ext += 1;
            }
            cbits -= 1;
        }

        if tableindex > 15 {
            /* use ESC-words */
            if x1 >= 15 {
                let linbits_x1 = (x1 - 15) as u16;
                debug_assert!(u32::from(linbits_x1) <= h.linmax);
                ext |= u32::from(linbits_x1) << 1;
                xbits = linbits as i32;
                x1 = 15;
            }

            if x2 >= 15 {
                let linbits_x2 = (x2 - 15) as u16;
                debug_assert!(u32::from(linbits_x2) <= h.linmax);
                ext <<= linbits;
                ext |= u32::from(linbits_x2);
                xbits += linbits as i32;
                x2 = 15;
            }
            xlen = 16;
        }

        if x2 != 0 {
            ext <<= 1;
            if gi.granule.xr[(i + 1) as usize] < 0.0 {
                ext += 1;
            }
            cbits -= 1;
        }

        debug_assert!((x1 | x2) < 16);

        x1 = x1 * xlen + x2;
        xbits -= cbits;
        cbits += i32::from(h.hlen[x1 as usize]);

        debug_assert!(cbits <= MAX_LENGTH);
        debug_assert!(xbits <= MAX_LENGTH);

        if cbits > 0 {
            acc = (acc << cbits) | u64::from(h.table[x1 as usize]);
            nacc += cbits;
            if nacc >= 32 {
                nacc -= 32;
                putbits_u32(gfc, (acc >> nacc) as u32, 32);
                acc &= (1u64 << nacc) - 1;
            }
        }
        if xbits > 0 {
            acc = (acc << xbits) | u64::from(ext);
            nacc += xbits;
            if nacc >= 32 {
                nacc -= 32;
                putbits_u32(gfc, (acc >> nacc) as u32, 32);
                acc &= (1u64 << nacc) - 1;
            }
        }
        bits += cbits + xbits;

        i += 2;
    }
    if nacc > 0 {
        putbits_u32(gfc, acc as u32, nacc);
    }
    bits
}

/// Port of `ShortHuffmancodebits()` (bitstream.c): Huffman-code
/// the big-values region of a short-block granule (two regions;
/// short blocks do not have a region2).
///
/// Note the discussion of huffmancodebits() on pages 28 and 29
/// of the IS, as well as the definitions of the side information
/// on pages 26 and 27.
fn ShortHuffmancodebits(gfc: &mut LameInternalFlags, gi: &GrInfo) -> i32 {
    let mut region1Start = 3 * gfc.scalefac_band.s[3];
    if region1Start > gi.huffman.big_values {
        region1Start = gi.huffman.big_values;
    }

    let mut bits = Huffmancode(gfc, gi.huffman.table_select[0] as u32, 0, region1Start, gi);
    bits += Huffmancode(
        gfc,
        gi.huffman.table_select[1] as u32,
        region1Start,
        gi.huffman.big_values,
        gi,
    );
    bits
}

/// Port of `LongHuffmancodebits()` (bitstream.c): Huffman-code
/// the big-values region of a long-block granule (three regions,
/// split at the scalefactor-band boundaries the region counts
/// name).
fn LongHuffmancodebits(gfc: &mut LameInternalFlags, gi: &GrInfo) -> i32 {
    let bigvalues = gi.huffman.big_values;
    debug_assert!(0 <= bigvalues && bigvalues <= SAMPLES_PER_GRANULE as i32);

    debug_assert!(gi.huffman.region0_count >= -1);
    debug_assert!(gi.huffman.region1_count >= -1);
    let mut i = gi.huffman.region0_count + 1;
    debug_assert!((i as usize) < gfc.scalefac_band.l.len());
    let mut region1Start = gfc.scalefac_band.l[i as usize];
    i += gi.huffman.region1_count + 1;
    debug_assert!((i as usize) < gfc.scalefac_band.l.len());
    let mut region2Start = gfc.scalefac_band.l[i as usize];

    if region1Start > bigvalues {
        region1Start = bigvalues;
    }

    if region2Start > bigvalues {
        region2Start = bigvalues;
    }

    let mut bits = Huffmancode(gfc, gi.huffman.table_select[0] as u32, 0, region1Start, gi);
    bits += Huffmancode(
        gfc,
        gi.huffman.table_select[1] as u32,
        region1Start,
        region2Start,
        gi,
    );
    bits += Huffmancode(
        gfc,
        gi.huffman.table_select[2] as u32,
        region2Start,
        bigvalues,
        gi,
    );
    bits
}

/// Port of `writeMainData()` (bitstream.c): write the main data
/// (scalefactors, Huffman-coded values, count1 region) of every
/// granule and channel of the current frame; returns the total
/// number of bits written.
fn writeMainData(gfc: &mut LameInternalFlags) -> i32 {
    let mut tot_bits = 0;

    if gfc.cfg.version == 1 {
        /* MPEG 1 */
        for gr in 0..2 {
            for ch in 0..gfc.cfg.channels_out {
                let gi = gfc.l3_side.tt[gr][ch as usize];
                let slen1 = slen1_tab[gi.quant.scalefac_compress as usize];
                let slen2 = slen2_tab[gi.quant.scalefac_compress as usize];
                let mut data_bits = 0;
                let mut sfb = 0;
                while sfb < gi.granule.sfbdivide {
                    if gi.quant.scalefac[sfb as usize] != SCALEFAC_SCFSI {
                        putbits2(gfc, gi.quant.scalefac[sfb as usize], slen1);
                        data_bits += slen1;
                    } /* else scfsi is used */
                    sfb += 1;
                }
                while sfb < gi.granule.sfbmax {
                    if gi.quant.scalefac[sfb as usize] != SCALEFAC_SCFSI {
                        putbits2(gfc, gi.quant.scalefac[sfb as usize], slen2);
                        data_bits += slen2;
                    } /* else scfsi is used */
                    sfb += 1;
                }
                debug_assert!(data_bits == gi.quant.part2_length);

                if gi.granule.block_type == SHORT_TYPE {
                    data_bits += ShortHuffmancodebits(gfc, &gi);
                } else {
                    data_bits += LongHuffmancodebits(gfc, &gi);
                }
                data_bits += huffman_coder_count1(gfc, &gi);
                /* does bitcount in quantize.c agree with actual
                 * bit count? */
                debug_assert!(data_bits == gi.huffman.part2_3_length + gi.quant.part2_length);
                tot_bits += data_bits;
            } /* for ch */
        } /* for gr */
    } else {
        /* MPEG 2 */
        let gr = 0;
        for ch in 0..gfc.cfg.channels_out {
            let gi = gfc.l3_side.tt[gr][ch as usize];
            let mut scale_bits = 0;
            debug_assert!(gi.quant.sfb_partition_table.is_some());
            /* C dereferences the pointer after the assert; an
             * empty table here panics on indexing, where C would
             * dereference NULL. */
            let sfb_partition_table = gi.quant.sfb_partition_table.unwrap_or(&[]);
            let mut data_bits = 0;
            let mut sfb = 0;

            if gi.granule.block_type == SHORT_TYPE {
                for sfb_partition in 0..4 {
                    let sfbs = sfb_partition_table[sfb_partition] / 3;
                    let slen = gi.quant.slen[sfb_partition];
                    for _ in 0..sfbs {
                        putbits2(gfc, Max(gi.quant.scalefac[(sfb * 3) as usize], 0), slen);
                        putbits2(gfc, Max(gi.quant.scalefac[(sfb * 3 + 1) as usize], 0), slen);
                        putbits2(gfc, Max(gi.quant.scalefac[(sfb * 3 + 2) as usize], 0), slen);
                        scale_bits += 3 * slen;
                        sfb += 1;
                    }
                }
                data_bits += ShortHuffmancodebits(gfc, &gi);
            } else {
                for sfb_partition in 0..4 {
                    let sfbs = sfb_partition_table[sfb_partition];
                    let slen = gi.quant.slen[sfb_partition];
                    for _ in 0..sfbs {
                        putbits2(gfc, Max(gi.quant.scalefac[sfb as usize], 0), slen);
                        scale_bits += slen;
                        sfb += 1;
                    }
                }
                data_bits += LongHuffmancodebits(gfc, &gi);
            }
            data_bits += huffman_coder_count1(gfc, &gi);
            /* does bitcount in quantize.c agree with actual bit
             * count? */
            debug_assert!(data_bits == gi.huffman.part2_3_length);
            debug_assert!(scale_bits == gi.quant.part2_length);
            tot_bits += scale_bits + data_bits;
        } /* for ch */
    } /* for gf */
    tot_bits
} /* main_data */

/// Port of `compute_flushbits()` (bitstream.c): the number of
/// bits required to flush all MP3 frames currently in the
/// buffer, which should be the same as the reservoir size. Only
/// call this routine between frames — only after all headers and
/// data have been added to the buffer by `format_bitstream()`.
///
/// Also computes `total_bytes_output`: the size of the MP3
/// output buffer if `lame_encode_flush_nogap()` was called right
/// now (buffered bytes, including frame headers which may not
/// have yet been sent to the MP3 buffer, plus the flush bits,
/// rounded up to whole bytes).
pub fn compute_flushbits(gfc: &LameInternalFlags, total_bytes_output: &mut i32) -> i32 {
    let cfg = &gfc.cfg;
    let esv = &gfc.sv_enc;
    let first_ptr = esv.w_ptr; /* first header to add to bitstream */
    let mut last_ptr = esv.h_ptr - 1; /* last header to add to bitstream */
    if last_ptr == -1 {
        last_ptr = MAX_HEADER_BUF as i32 - 1;
    }

    /* add this many bits to bitstream so we can flush all headers */
    let mut flushbits = esv.header[last_ptr as usize].write_timing - gfc.bs.totbit;
    *total_bytes_output = flushbits;

    if flushbits >= 0 {
        /* if flushbits >= 0, some headers have not yet been written */
        /* reduce flushbits by the size of the headers */
        let mut remaining_headers = 1 + last_ptr - first_ptr;
        if last_ptr < first_ptr {
            remaining_headers = 1 + last_ptr - first_ptr + MAX_HEADER_BUF as i32;
        }
        flushbits -= remaining_headers * 8 * cfg.sideinfo_len;
    }

    /* finally, add some bits so that the last frame is complete.
     * These bits are not necessary to decode the last frame, but
     * some decoders will ignore last frame if these bits are
     * missing */
    let bitsPerFrame = getframebits(gfc);
    flushbits += bitsPerFrame;
    *total_bytes_output += bitsPerFrame;
    /* round up: */
    if *total_bytes_output % 8 != 0 {
        *total_bytes_output = 1 + (*total_bytes_output / 8);
    } else {
        *total_bytes_output /= 8;
    }
    *total_bytes_output += gfc.bs.buf_byte_idx + 1;

    flushbits
}

/// Port of `flush_bitstream()` (bitstream.c): pad the stream
/// with ancillary data so every queued frame is complete, and
/// reset the reservoir accounting.
pub fn flush_bitstream(gfc: &mut LameInternalFlags) {
    let mut last_ptr = gfc.sv_enc.h_ptr - 1; /* last header to add to bitstream */
    if last_ptr == -1 {
        last_ptr = MAX_HEADER_BUF as i32 - 1;
    }

    let mut nbytes = 0;
    let flushbits = compute_flushbits(gfc, &mut nbytes);
    if flushbits < 0 {
        lame_errorf(Some(gfc), "strange error flushing buffer ... \n");
        return;
    }
    drain_into_ancillary(gfc, flushbits);

    /* check that 100% of the last frame has been written to
     * bitstream */
    debug_assert!(
        gfc.sv_enc.header[last_ptr as usize].write_timing + getframebits(gfc) == gfc.bs.totbit
    );

    /* we have padded out all frames with ancillary data, which is
     * the same as filling the bitreservoir with ancillary data,
     * so: */
    gfc.sv_enc.ResvSize = 0;
    gfc.l3_side.main_data_begin = 0;
}

/// Port of `add_dummy_byte()` (bitstream.c): write `n` copies of
/// `val` into the stream ahead of any queued headers, shifting
/// every header's due position by the same amount. Used to
/// prepend tags (ID3/Xing) in front of the frame data.
pub fn add_dummy_byte(gfc: &mut LameInternalFlags, val: u8, mut n: u32) {
    while n > 0 {
        n -= 1;
        putbits_noheaders(gfc, i32::from(val), 8);

        for header in gfc.sv_enc.header.iter_mut() {
            header.write_timing += 8;
        }
    }
}

/// Port of `format_bitstream()` (bitstream.c): called after a
/// frame of audio has been quantized and coded; writes the
/// encoded audio to the bitstream. Note that from a Layer 3
/// encoder's perspective the bit stream is primarily a series of
/// main_data() blocks, with header and side information inserted
/// at the proper locations to maintain framing (see Figure A.7
/// in the IS).
///
/// Returns 0, or `LAME_INTERNALERROR` when the bits written
/// disagree with the bit reservoir. The error is kept
/// (`sv_enc.internal_error`): every later encode call fails too.
pub fn format_bitstream(gfc: &mut LameInternalFlags) -> i32 {
    let mut consistent = 1;

    let bitsPerFrame = getframebits(gfc);
    let resvDrain_pre = gfc.l3_side.resvDrain_pre;
    drain_into_ancillary(gfc, resvDrain_pre);

    encodeSideInfo2(gfc, bitsPerFrame);
    let mut bits = 8 * gfc.cfg.sideinfo_len;
    bits += writeMainData(gfc);
    let resvDrain_post = gfc.l3_side.resvDrain_post;
    drain_into_ancillary(gfc, resvDrain_post);
    bits += resvDrain_post;

    gfc.l3_side.main_data_begin += (bitsPerFrame - bits) / 8;

    /* compare number of bits needed to clear all buffered mp3
     * frames with what we think the resvsize is: */
    let mut nbytes = 0;
    if compute_flushbits(gfc, &mut nbytes) != gfc.sv_enc.ResvSize {
        lame_errorf(
            Some(gfc),
            "Internal buffer inconsistency. flushbits <> ResvSize",
        );
        consistent = 0;
    }

    /* compare main_data_begin for the next frame with what we
     * think the resvsize is: */
    if gfc.l3_side.main_data_begin * 8 != gfc.sv_enc.ResvSize {
        let msg = format!(
            "bit reservoir error: \n\
             l3_side->main_data_begin: {} \n\
             Resvoir size:             {} \n\
             resv drain (post)         {} \n\
             resv drain (pre)          {} \n\
             header and sideinfo:      {} \n\
             data bits:                {} \n\
             total bits:               {} (remainder: {}) \n\
             bitsperframe:             {} \n",
            8 * gfc.l3_side.main_data_begin,
            gfc.sv_enc.ResvSize,
            gfc.l3_side.resvDrain_post,
            gfc.l3_side.resvDrain_pre,
            8 * gfc.cfg.sideinfo_len,
            bits - gfc.l3_side.resvDrain_post - 8 * gfc.cfg.sideinfo_len,
            bits,
            bits % 8,
            bitsPerFrame,
        );
        lame_errorf(Some(gfc), &msg);

        lame_errorf(
            Some(gfc),
            "This is a fatal error.  It has several possible causes:",
        );
        lame_errorf(
            Some(gfc),
            "90%  LAME compiled with buggy version of gcc using advanced optimizations",
        );
        lame_errorf(Some(gfc), " 9%  Your system is overclocked");
        lame_errorf(Some(gfc), " 1%  bug in LAME encoding library");

        gfc.sv_enc.ResvSize = gfc.l3_side.main_data_begin * 8;
        consistent = 0;
    }
    debug_assert!(gfc.bs.totbit % 8 == 0);

    if gfc.bs.totbit > 1_000_000_000 {
        /* to avoid totbit overflow, (at 8h encoding at 128kbs)
         * lets reset bit counter */
        let totbit = gfc.bs.totbit;
        for header in gfc.sv_enc.header.iter_mut() {
            header.write_timing -= totbit;
        }
        gfc.bs.totbit = 0;
    }

    if consistent == 0 {
        gfc.sv_enc.internal_error = 1;
        return LameErrorcodes::LAME_INTERNALERROR as i32;
    }
    0
}

/// Port of `do_gain_analysis()` (bitstream.c) in the
/// no-`HAVE_MPG123` build: the decoder is excluded from this
/// port (PORTING.md), so the finished bytes are not re-decoded
/// for ReplayGain/peak analysis and `minimum` is returned
/// unchanged, exactly as the C preprocessor leaves it.
fn do_gain_analysis(_gfc: &mut LameInternalFlags, _buffer: &[u8], minimum: i32) -> i32 {
    minimum
}

/// Port of `do_copy_buffer()` (bitstream.c): copy the buffered
/// bytes into `buffer` and reset the bit buffer. Returns the
/// byte count, 0 when nothing is buffered, or -1 when `buffer`
/// is too small (an empty slice is the C NULL buffer).
fn do_copy_buffer(gfc: &mut LameInternalFlags, buffer: &mut [u8]) -> i32 {
    let minimum = gfc.bs.buf_byte_idx + 1;
    if minimum <= 0 {
        return 0;
    }
    let size = i32::try_from(buffer.len()).unwrap_or(i32::MAX);
    if minimum > size {
        return -1; /* buffer is too small, or there is none */
    }
    buffer[..minimum as usize].copy_from_slice(&gfc.bs.buf[..minimum as usize]);
    gfc.bs.buf_byte_idx = -1;
    gfc.bs.buf_bit_idx = 0;
    minimum
}

/// Port of `copy_buffer()` (bitstream.c): copy data out of the
/// internal MP3 bit buffer into the user-supplied `buffer`
/// (sized by the slice; the C size argument is folded in).
///
/// `mp3data` = 0 indicates data in buffer is ID3/VBR tags;
/// `mp3data` = 1 indicates real MP3 frame data, which also
/// updates the music CRC and the written-byte count that the
/// Xing/LAME header reports for seeking.
pub fn copy_buffer(gfc: &mut LameInternalFlags, buffer: &mut [u8], mp3data: i32) -> i32 {
    let minimum = do_copy_buffer(gfc, buffer);
    if minimum > 0 && mp3data != 0 {
        UpdateMusicCRC(&mut gfc.nMusicCRC, &buffer[..minimum as usize]);

        /* sum number of bytes belonging to the mp3 stream. This
         * info will be written into the Xing/LAME header for
         * seeking */
        gfc.VBR_seek_table.nBytesWritten += minimum as u64;

        return do_gain_analysis(gfc, buffer, minimum);
    } /* if (mp3data) */
    minimum
}

/// Port of `init_bit_stream_w()` (bitstream.c): reset the header
/// queue and allocate the zeroed internal bit buffer. The C
/// allocation-failure return (-1 with ERRORF) has no counterpart:
/// `Vec` allocation aborts instead of returning NULL, so this
/// always returns 0.
pub fn init_bit_stream_w(gfc: &mut LameInternalFlags) -> i32 {
    gfc.sv_enc.h_ptr = 0;
    gfc.sv_enc.w_ptr = 0;
    gfc.sv_enc.header[gfc.sv_enc.h_ptr as usize].write_timing = 0;

    gfc.bs.buf = vec![0; BUFFER_SIZE];
    gfc.bs.buf_size = BUFFER_SIZE as i32;
    gfc.bs.buf_byte_idx = -1;
    gfc.bs.buf_bit_idx = 0;
    gfc.bs.totbit = 0;
    0
}

/* end of bitstream.c */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::MpegMode;

    /// Fresh encoder state with the bit buffer allocated and the
    /// next header due far in the future, so plain `putbits2`
    /// writes never trigger header insertion.
    fn make_gfc() -> LameInternalFlags {
        let mut gfc = LameInternalFlags::default();
        assert_eq!(init_bit_stream_w(&mut gfc), 0);
        gfc.sv_enc.header[0].write_timing = i32::MAX;
        gfc
    }

    /// Read `n` bits MSB-first from the start of the bit buffer.
    fn read_bits(gfc: &LameInternalFlags, start: i32, n: i32) -> u32 {
        let mut value = 0u32;
        for k in 0..n {
            let pos = start + k;
            let byte = gfc.bs.buf[(pos / 8) as usize];
            let bit = (byte >> (7 - (pos % 8))) & 1;
            value = (value << 1) | u32::from(bit);
        }
        value
    }

    #[test]
    fn putbits_round_trip_across_byte_boundaries() {
        let mut gfc = make_gfc();
        /* Widths cover the in-byte path, the fast multi-byte
         * path, and the widest legal write (j < MAX_LENGTH - 2). */
        let writes: [(i32, i32); 8] = [
            (0b101, 3),
            (0xAB, 8),
            (1, 1),
            (0x1234, 13),
            (0, 5),
            (0x1FFF_FFFF, 29),
            (0x7F, 7),
            (2, 2),
        ];
        let mut pos = 0;
        for &(val, j) in &writes {
            putbits2(&mut gfc, val, j);
            assert_eq!(read_bits(&gfc, pos, j), val as u32, "val={val:#x} j={j}");
            pos += j;
            assert_eq!(gfc.bs.totbit, pos);
        }
        /* 68 bits written: byte index of the partial byte, and
         * the bits still free in it. */
        assert_eq!(gfc.bs.buf_byte_idx, 8);
        assert_eq!(gfc.bs.buf_bit_idx, 4);
    }

    #[test]
    fn putbits_noheaders_and_zero_width() {
        let mut gfc = make_gfc();
        /* Header due immediately, but noheaders ignores it. */
        gfc.sv_enc.header[0].write_timing = 0;
        putbits_noheaders(&mut gfc, 0xA5, 8);
        putbits_noheaders(&mut gfc, 0xFF, 0);
        putbits2(&mut gfc, 0xFF, -3);
        assert_eq!(gfc.bs.buf[0], 0xA5);
        assert_eq!(gfc.bs.totbit, 8);
        assert_eq!(gfc.sv_enc.w_ptr, 0);
    }

    #[test]
    fn putbits_u32_writes_full_word() {
        let mut gfc = make_gfc();
        putbits_u32(&mut gfc, 0xDEAD_BEEF, 32);
        putbits_u32(&mut gfc, 0xA, 4);
        assert_eq!(&gfc.bs.buf[..5], &[0xDE, 0xAD, 0xBE, 0xEF, 0xA0]);
        assert_eq!(gfc.bs.totbit, 36);
    }

    #[test]
    fn putbits_inserts_header_at_write_timing() {
        let mut gfc = make_gfc();
        gfc.cfg.sideinfo_len = 4;
        gfc.sv_enc.header[0].buf[..4].copy_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
        gfc.sv_enc.header[0].write_timing = 16;
        gfc.sv_enc.h_ptr = 1;
        gfc.sv_enc.w_ptr = 0;

        putbits2(&mut gfc, 0x1234, 16);
        assert_eq!(&gfc.bs.buf[..2], &[0x12, 0x34]);
        assert_eq!(gfc.sv_enc.w_ptr, 0);

        /* The next write crosses the due position: the queued
         * header lands between the two data writes. */
        putbits2(&mut gfc, 0x56, 8);
        assert_eq!(
            &gfc.bs.buf[..7],
            &[0x12, 0x34, 0xFF, 0xFB, 0x90, 0x00, 0x56]
        );
        assert_eq!(gfc.bs.totbit, 56);
        assert_eq!(gfc.sv_enc.w_ptr, 1);
    }

    #[test]
    fn mpeg_header_word_known_headers() {
        /* MPEG-1 Layer III, 128 kbps (index 9), 44.1 kHz
         * (index 0), no padding, stereo: FF FB 90 00. */
        let mut cfg = SessionConfig {
            version: 1,
            samplerate_out: 44100,
            samplerate_index: 0,
            mode: MpegMode::STEREO,
            ..SessionConfig::default()
        };
        assert_eq!(mpeg_header_word(&cfg, 9, 0, 0), 0xFFFB_9000);
        /* Joint stereo + padding + original bit. */
        cfg.mode = MpegMode::JOINT_STEREO;
        cfg.original = 1;
        assert_eq!(mpeg_header_word(&cfg, 9, 1, 0), 0xFFFB_9244);
        /* MPEG-2, 64 kbps (index 8), 22.05 kHz, mono:
         * FF F3 80 C0. */
        let cfg2 = SessionConfig {
            version: 0,
            samplerate_out: 22050,
            samplerate_index: 0,
            mode: MpegMode::MONO,
            ..SessionConfig::default()
        };
        assert_eq!(mpeg_header_word(&cfg2, 8, 0, 0), 0xFFF3_80C0);
        /* Error protection clears the protection-absent bit. */
        let cfg3 = SessionConfig {
            error_protection: 1,
            ..cfg2
        };
        assert_eq!(mpeg_header_word(&cfg3, 8, 0, 0), 0xFFF2_80C0);
    }

    #[test]
    fn crc_writeheader_known_vector() {
        let mut gfc = LameInternalFlags::default();
        gfc.cfg.sideinfo_len = 6;
        let mut header = [0xFF, 0xFB, 0x90, 0x00, 0, 0];
        CRC_writeheader(&gfc, &mut header);
        assert_eq!(&header[4..6], &[0xE0, 0x07]);

        /* Side-information bytes join the CRC from byte 6. */
        gfc.cfg.sideinfo_len = 8;
        let mut header = [0xFF, 0xFB, 0x90, 0x40, 0, 0, 0x12, 0x34];
        CRC_writeheader(&gfc, &mut header);
        assert_eq!(&header[4..6], &[0xA9, 0xA5]);
    }

    #[test]
    fn frame_bits_and_buffer_constraint() {
        let mut gfc = LameInternalFlags::default();
        gfc.cfg.version = 1;
        gfc.cfg.samplerate_out = 44100;
        gfc.ov_enc.bitrate_index = 9; /* 128 kbps */
        /* 128 kbps / 44.1 kHz MPEG-1 frame: 417 bytes. */
        assert_eq!(getframebits(&gfc), 417 * 8);
        gfc.ov_enc.padding = 1;
        assert_eq!(getframebits(&gfc), 418 * 8);

        let cfg = gfc.cfg;
        assert_eq!(
            get_max_frame_buffer_size_by_constraint(&cfg, BufferConstraint::MDB_DEFAULT as i32),
            8 * 1440
        );
        /* Strict ISO: 320 kbps at 44.1 kHz = 1044 bytes. */
        assert_eq!(
            get_max_frame_buffer_size_by_constraint(&cfg, BufferConstraint::MDB_STRICT_ISO as i32),
            1044 * 8
        );
        assert_eq!(
            get_max_frame_buffer_size_by_constraint(&cfg, BufferConstraint::MDB_MAXIMUM as i32),
            7680 * 2
        );
    }

    #[test]
    fn drain_into_ancillary_writes_lame_and_version() {
        let mut gfc = make_gfc();
        gfc.cfg.disable_reservoir = 1; /* ancillary flag stays 0 */
        drain_into_ancillary(&mut gfc, 40);
        assert_eq!(&gfc.bs.buf[..5], b"LAME\0");
        assert_eq!(gfc.bs.totbit, 40);

        let mut gfc = make_gfc();
        gfc.cfg.disable_reservoir = 1;
        let version = get_lame_short_version();
        let total = 32 + 8 * version.len() as i32;
        drain_into_ancillary(&mut gfc, total);
        assert_eq!(&gfc.bs.buf[..4], b"LAME");
        assert_eq!(&gfc.bs.buf[4..4 + version.len()], version.as_bytes());
        assert_eq!(gfc.bs.totbit, total);
    }

    #[test]
    fn add_dummy_byte_shifts_header_timing() {
        let mut gfc = make_gfc();
        gfc.sv_enc.header[0].write_timing = 100;
        add_dummy_byte(&mut gfc, 0x49, 2);
        assert_eq!(&gfc.bs.buf[..2], &[0x49, 0x49]);
        assert_eq!(gfc.bs.totbit, 16);
        assert_eq!(gfc.sv_enc.header[0].write_timing, 116);
        assert_eq!(gfc.sv_enc.header[7].write_timing, 16);
    }

    #[test]
    fn copy_buffer_round_trip_and_too_small() {
        let mut gfc = make_gfc();
        putbits_noheaders(&mut gfc, 0xFFFB, 16);
        putbits_noheaders(&mut gfc, 0x90, 8);

        let mut small = [0u8; 2];
        assert_eq!(copy_buffer(&mut gfc, &mut small, 0), -1);
        /* Nothing was consumed by the failed copy. */
        let mut out = [0u8; 16];
        assert_eq!(copy_buffer(&mut gfc, &mut out, 0), 3);
        assert_eq!(&out[..3], &[0xFF, 0xFB, 0x90]);
        /* Buffer drained: next copy reports 0 bytes. */
        assert_eq!(copy_buffer(&mut gfc, &mut out, 0), 0);
    }

    #[test]
    fn huffman_count1_zero_quad() {
        let mut gfc = make_gfc();
        let mut gi = GrInfo::default();
        gi.huffman.big_values = 0;
        gi.huffman.count1 = 4;
        gi.huffman.count1table_select = 0;
        /* One all-zero quadruple: table 32, p = 0, hlen = 1. */
        let bits = huffman_coder_count1(&mut gfc, &gi);
        assert_eq!(bits, i32::from(ht[32].hlen[0]));
        assert_eq!(gfc.bs.totbit, bits);
    }

    #[test]
    fn huffmancode_table_zero_writes_nothing() {
        let mut gfc = make_gfc();
        let gi = GrInfo::default();
        assert_eq!(Huffmancode(&mut gfc, 0, 0, 16, &gi), 0);
        assert_eq!(gfc.bs.totbit, 0);
    }
}
