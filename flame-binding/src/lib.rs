//! FLAME encoder engine for `@ndqp/bun-rusty-mp3`, as its own
//! dynamically-loaded native module (`bun-rusty-mp3-flame.<triple>.node`).
//!
//! The main binding is MIT/Apache and contains no FLAME code. This
//! module wraps the vendored `flame-rs` crate (a Rust port of
//! Forecast's FLAME modifications to LAME, LGPL-2.0-or-later) and is
//! `require()`d lazily by `lib/wrapper.js` only when the user selects
//! `engine: 'flame'` (or `'auto'` resolves to flame) — the classic
//! LGPL dynamic-linking arrangement: delete this file and the rusty
//! engine keeps working; replace it with a build from modified
//! `flame-rs` source and the main library uses it unchanged.
//!
//! The JS surface mirrors the main binding's `NativeMp3` exactly
//! (same method names and shapes), so the wrapper treats both
//! engines uniformly.

use napi::bindgen_prelude::{Buffer, BufferSlice};
use napi::{Error as NapiError, Result, Status};
use napi_derive::napi;

use flame_rs::api::{LameT, VbrMode};
use flame_rs::lame::{
    lame_close, lame_encode_buffer, lame_encode_flush, lame_init, lame_init_params,
};
use flame_rs::set_get::{
    lame_get_brate, lame_get_encoder_delay, lame_set_VBR, lame_set_bWriteVbrTag, lame_set_brate,
    lame_set_in_samplerate, lame_set_num_channels,
};

fn bad_arg(msg: &str) -> NapiError {
    NapiError::new(Status::InvalidArg, msg.to_string())
}

/// Creation options, same shape as the main binding's `Mp3Options`
/// minus the engine/VBR fields (FLAME is CBR-only).
#[napi(object)]
pub struct FlameOptions {
    pub channels: u32,
    pub sample_rate: u32,
    pub bitrate_kbps: u32,
}

/// One FLAME encoder instance.
///
/// No Xing/LAME tag frame is written (`bWriteVbrTag = 0`): the tag
/// carries stream totals only known at flush, and this API hands
/// packets to JS as they are produced, so a reserved tag frame could
/// never be patched. Audio frames are identical either way; the
/// stream simply starts with audio, like lamejs output. Encoder
/// delay is LAME's 576 samples/channel.
#[napi]
pub struct NativeFlame {
    gfp: LameT,
    channels: u16,
    sample_rate: u32,
    bitrate_kbps: u32,
    encoder_delay: u32,
    finished: bool,
    /// Reused output scratch for `lame_encode_buffer`/`flush`.
    out_scratch: Vec<u8>,
    /// Reused s16 conversion scratches (the LAME API takes `&[i16]`).
    left_scratch: Vec<i16>,
    right_scratch: Vec<i16>,
    /// Reused drain scratch for the `*_into` methods.
    drain_scratch: Vec<u8>,
}

impl NativeFlame {
    pub fn new(opts: &FlameOptions) -> Result<Self> {
        if opts.channels != 1 && opts.channels != 2 {
            return Err(bad_arg("channels must be 1 (mono) or 2 (stereo)"));
        }
        if opts.sample_rate != 44100 && opts.sample_rate != 48000 {
            return Err(bad_arg(
                "engine 'flame' requires 44100 or 48000 Hz sample rate",
            ));
        }
        if !(32..=320).contains(&opts.bitrate_kbps) || opts.bitrate_kbps > 160 * opts.channels {
            return Err(bad_arg(
                "engine 'flame' requires CBR 32-320 kbps, at most 160 kbps per channel",
            ));
        }
        let mut gfp = lame_init();
        let g = match gfp.as_deref_mut() {
            Some(g) => g,
            None => return Err(bad_arg("flame: lame_init failed")),
        };
        lame_set_num_channels(g, opts.channels as i32);
        lame_set_in_samplerate(g, opts.sample_rate as i32);
        lame_set_brate(g, opts.bitrate_kbps as i32);
        lame_set_VBR(g, VbrMode::vbr_off);
        lame_set_bWriteVbrTag(g, 0);
        if lame_init_params(g) != 0 {
            return Err(bad_arg(&format!(
                "flame: unsupported configuration ({} ch, {} Hz, {} kbps)",
                opts.channels, opts.sample_rate, opts.bitrate_kbps
            )));
        }
        let bitrate_kbps = lame_get_brate(g) as u32;
        let encoder_delay = lame_get_encoder_delay(g) as u32;
        Ok(Self {
            gfp,
            channels: opts.channels as u16,
            sample_rate: opts.sample_rate,
            bitrate_kbps,
            encoder_delay,
            finished: false,
            out_scratch: vec![0; 1 << 16],
            left_scratch: Vec::new(),
            right_scratch: Vec::new(),
            drain_scratch: Vec::new(),
        })
    }

    fn encode_i16(&mut self, left: &[i16], right: &[i16], out: &mut Vec<u8>) -> Result<()> {
        // Worst case output for one chunk plus lookahead drain.
        let need = left.len() * 2 + (1 << 16);
        if self.out_scratch.len() < need {
            self.out_scratch.resize(need, 0);
        }
        let g = match self.gfp.as_deref_mut() {
            Some(g) => g,
            None => return Err(bad_arg("flame: encoder already closed")),
        };
        let out_len = self.out_scratch.len() as i32;
        let written = lame_encode_buffer(
            g,
            left,
            right,
            left.len() as i32,
            &mut self.out_scratch,
            out_len,
        );
        if written < 0 {
            return Err(bad_arg(&format!("flame: encode failed ({written})")));
        }
        out.extend_from_slice(&self.out_scratch[..written as usize]);
        Ok(())
    }

    /// Encode s16le PCM bytes (mono: `right` ignored; stereo with
    /// `right == None`: `left` is interleaved). Appends produced
    /// MP3 bytes to `out`.
    fn encode_s16le(&mut self, left: &[u8], right: Option<&[u8]>, out: &mut Vec<u8>) -> Result<()> {
        if self.finished {
            return Err(bad_arg(
                "cannot encode after flush(): this Mp3Encoder is finished",
            ));
        }
        if left.len() % 2 != 0 {
            return Err(bad_arg("PCM byte length must be even (s16le samples)"));
        }
        if self.channels == 1 {
            fill_i16(&mut self.left_scratch, left);
            // Mono: LAME reads only the left channel.
            let l = std::mem::take(&mut self.left_scratch);
            let result = self.encode_i16(&l, &[], out);
            self.left_scratch = l;
            return result;
        }
        match right {
            Some(r) => {
                if r.len() != left.len() {
                    return Err(bad_arg(&format!(
                        "left and right must have the same length: got {} and {} bytes",
                        left.len(),
                        r.len()
                    )));
                }
                if r.len() % 2 != 0 {
                    return Err(bad_arg("PCM byte length must be even (s16le samples)"));
                }
                fill_i16(&mut self.left_scratch, left);
                fill_i16(&mut self.right_scratch, r);
            }
            None => {
                let frames = left.len() / 4;
                self.left_scratch.resize(frames, 0);
                self.right_scratch.resize(frames, 0);
                for i in 0..frames {
                    self.left_scratch[i] = i16::from_le_bytes([left[4 * i], left[4 * i + 1]]);
                    self.right_scratch[i] = i16::from_le_bytes([left[4 * i + 2], left[4 * i + 3]]);
                }
            }
        }
        // Take the scratches out so `encode_i16` can borrow self.
        let l = std::mem::take(&mut self.left_scratch);
        let r = std::mem::take(&mut self.right_scratch);
        let result = self.encode_i16(&l, &r, out);
        self.left_scratch = l;
        self.right_scratch = r;
        result
    }

    fn flush_into_vec(&mut self, out: &mut Vec<u8>) -> Result<()> {
        loop {
            let g = match self.gfp.as_deref_mut() {
                Some(g) => g,
                None => return Err(bad_arg("flame: encoder already closed")),
            };
            let out_len = self.out_scratch.len() as i32;
            let written = lame_encode_flush(g, &mut self.out_scratch, out_len);
            if written < 0 {
                return Err(bad_arg(&format!("flame: flush failed ({written})")));
            }
            if written == 0 {
                break;
            }
            out.extend_from_slice(&self.out_scratch[..written as usize]);
        }
        Ok(())
    }
}

impl Drop for NativeFlame {
    fn drop(&mut self) {
        lame_close(&mut self.gfp);
    }
}

/// Convert s16le bytes into a reused i16 scratch.
fn fill_i16(scratch: &mut Vec<i16>, bytes: &[u8]) {
    scratch.clear();
    scratch.extend(
        bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]])),
    );
}

#[napi]
impl NativeFlame {
    #[napi]
    pub fn channels(&self) -> u32 {
        self.channels as u32
    }

    #[napi]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[napi]
    pub fn bitrate_kbps(&self) -> u32 {
        self.bitrate_kbps
    }

    #[napi]
    pub fn samples_per_frame(&self) -> u32 {
        1152
    }

    #[napi]
    pub fn encoder_delay(&self) -> u32 {
        self.encoder_delay
    }

    #[napi]
    pub fn decoder_delay(&self) -> u32 {
        529
    }

    #[napi]
    pub fn engine(&self) -> String {
        "flame".to_string()
    }

    #[napi]
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    #[napi]
    pub fn encode(&mut self, left: BufferSlice, right: Option<BufferSlice>) -> Result<Buffer> {
        let right_ref = right.as_deref();
        let mut out = Vec::new();
        self.encode_s16le(&left, right_ref, &mut out)?;
        Ok(Buffer::from(out))
    }

    #[napi]
    pub fn encode_into(
        &mut self,
        left: BufferSlice,
        right: Option<BufferSlice>,
        mut out: BufferSlice,
    ) -> Result<u32> {
        let right_ref = right.as_deref();
        self.drain_scratch.clear();
        let mut scratch = std::mem::take(&mut self.drain_scratch);
        let result = self.encode_s16le(&left, right_ref, &mut scratch);
        self.drain_scratch = scratch;
        result?;
        if self.drain_scratch.len() > out.len() {
            return Err(bad_arg(&format!(
                "output buffer too small: need {} bytes for this chunk's MP3 packets, got {}",
                self.drain_scratch.len(),
                out.len()
            )));
        }
        let n = self.drain_scratch.len();
        out[..n].copy_from_slice(&self.drain_scratch);
        Ok(n as u32)
    }

    #[napi]
    pub fn flush(&mut self) -> Result<Buffer> {
        if self.finished {
            return Ok(Buffer::from(vec![]));
        }
        self.finished = true;
        let mut out = Vec::new();
        self.flush_into_vec(&mut out)?;
        Ok(Buffer::from(out))
    }

    #[napi]
    pub fn flush_into(&mut self, mut out: BufferSlice) -> Result<u32> {
        if self.finished {
            return Ok(0);
        }
        self.finished = true;
        self.drain_scratch.clear();
        let mut scratch = std::mem::take(&mut self.drain_scratch);
        let result = self.flush_into_vec(&mut scratch);
        self.drain_scratch = scratch;
        result?;
        if self.drain_scratch.len() > out.len() {
            return Err(bad_arg(&format!(
                "output buffer too small: need {} bytes for the flushed MP3 tail, got {}",
                self.drain_scratch.len(),
                out.len()
            )));
        }
        let n = self.drain_scratch.len();
        out[..n].copy_from_slice(&self.drain_scratch);
        Ok(n as u32)
    }
}

/// JS entry point: `createFlame({ channels, sampleRate, bitrateKbps })`.
#[napi]
pub fn create_flame(opts: FlameOptions) -> Result<NativeFlame> {
    NativeFlame::new(&opts)
}
