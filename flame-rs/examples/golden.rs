//! Golden-gate encoder: WAV (16-bit PCM) -> MP3 via the lame API,
//! configured exactly like `lame --cbr -b <kbps>` (channels and
//! sample rate from the WAV, brate set, VBR off; everything else
//! left to lame_init_params defaults incl. FLAME podcast defaults).
//!
//! Usage: golden <in.wav> <out.mp3> <kbps> [chunk_frames]

use flame_rs::api::VbrMode;
use flame_rs::lame::{
    lame_close, lame_encode_buffer, lame_encode_flush, lame_init, lame_init_params,
};
use flame_rs::set_get::{
    lame_set_VBR, lame_set_brate, lame_set_flame_option, lame_set_in_samplerate,
    lame_set_num_channels,
};
use flame_rs::vbr_tag::lame_get_lametag_frame;

fn read_wav(path: &str) -> (i32, i32, Vec<i16>, Vec<i16>) {
    let data = std::fs::read(path).expect("read wav");
    assert_eq!(&data[0..4], b"RIFF");
    let mut channels = 0i32;
    let mut rate = 0i32;
    let mut pcm: Vec<i16> = Vec::new();
    let mut i = 12usize;
    while i + 8 <= data.len() {
        let id = &data[i..i + 4];
        let size = u32::from_le_bytes(data[i + 4..i + 8].try_into().unwrap()) as usize;
        if id == b"fmt " {
            channels = u16::from_le_bytes(data[i + 10..i + 12].try_into().unwrap()) as i32;
            rate = u32::from_le_bytes(data[i + 12..i + 16].try_into().unwrap()) as i32;
        } else if id == b"data" {
            pcm = data[i + 8..i + 8 + size]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            break;
        }
        i += 8 + size + (size % 2);
    }
    let frames = pcm.len() / channels as usize;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for f in 0..frames {
        left.push(pcm[f * channels as usize]);
        right.push(if channels == 2 {
            pcm[f * channels as usize + 1]
        } else {
            pcm[f]
        });
    }
    (channels, rate, left, right)
}

fn run() {
    let args: Vec<String> = std::env::args().collect();
    let (wav, out, kbps) = (&args[1], &args[2], args[3].parse::<i32>().unwrap());
    let chunk: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(4096);
    let (channels, rate, left, right) = read_wav(wav);

    let mut gfp = lame_init();
    let g = gfp.as_deref_mut().expect("lame_init");
    assert_eq!(lame_set_num_channels(g, channels), 0);
    assert_eq!(lame_set_in_samplerate(g, rate), 0);
    assert_eq!(lame_set_brate(g, kbps), 0);
    assert_eq!(lame_set_VBR(g, VbrMode::vbr_off), 0);
    for opt in args.iter().skip(5) {
        let (name, value) = opt.split_once('=').expect("name=value");
        let value: f64 = value.parse().expect("option value");
        assert_eq!(lame_set_flame_option(g, Some(name), value), 0, "{opt}");
    }
    assert_eq!(lame_init_params(g), 0);
    if std::env::var_os("DUMP_PARAMS").is_some() {
        eprintln!("enabled={}", g.flame.enabled);
        eprintln!("lookahead={}", g.flame.lookahead);
        eprintln!("p={}", g.flame.p);
        eprintln!("alpha={}", g.flame.alpha);
        eprintln!("tilt={}", g.flame.tilt);
        eprintln!("kappa={}", g.flame.kappa);
        eprintln!("hole_db={}", g.flame.hole_db);
        eprintln!("hole_p={}", g.flame.hole_p);
        eprintln!("tau={}", g.flame.tau);
        eprintln!("rho1={}", g.flame.rho1);
        eprintln!("rho2={}", g.flame.rho2);
        eprintln!("endval={}", g.flame.endval);
        eprintln!("ptstep={}", g.flame.ptstep);
        eprintln!("fine={}", g.flame.fine);
        eprintln!("gdown={}", g.flame.gdown);
        eprintln!("gup={}", g.flame.gup);
        eprintln!("iters={}", g.flame.iters);
        eprintln!("mask_blend={}", g.flame.mask_blend);
        eprintln!("mask_tonal={}", g.flame.mask_tonal);
        eprintln!("mask_up={}", g.flame.mask_up);
        eprintln!("mask_lo={}", g.flame.mask_lo);
        eprintln!("hf_offset={}", g.flame.hf_offset);
        eprintln!("side_mask={}", g.flame.side_mask);
        eprintln!("hf_rolloff={}", g.flame.hf_rolloff);
        eprintln!("stereo_hf={}", g.flame.stereo_hf);
        eprintln!("stereo_p_hi={}", g.flame.stereo_p_hi);
        eprintln!("p_hi={}", g.flame.p_hi);
        eprintln!("alpha_band={}", g.flame.alpha_band);
        eprintln!("hyst={}", g.flame.hyst);
        eprintln!("nn_scale={}", g.flame.nn_scale);
        eprintln!("mus_nn_scale={}", g.flame.mus_nn_scale);
        eprintln!("hole_lam_cap={}", g.flame.hole_lam_cap);
        eprintln!("side_kappa={}", g.flame.side_kappa);
        eprintln!("side_hfcap={}", g.flame.side_hfcap);
        eprintln!("rdoq={}", g.flame.rdoq);
        eprintln!("sf_polish={}", g.flame.sf_polish);
        eprintln!("reset_frame={}", g.flame.reset_frame);
        eprintln!("scfsi={}", g.flame.scfsi);
        eprintln!("verbose={}", g.flame.verbose);
        eprintln!("side_cut={}", g.flame.side_cut);
        eprintln!("air_mono={}", g.flame.air_mono);
        eprintln!("stereo_air={}", g.flame.stereo_air);
        eprintln!("air_target={}", g.flame.air_target);
        eprintln!("quad_bias={}", g.flame.quad_bias);
        eprintln!("short_air={}", g.flame.short_air);
        eprintln!("c1_fill={}", g.flame.c1_fill);
        eprintln!("sfb21_w={}", g.flame.sfb21_w);
        eprintln!("msfix_hi_hz={}", g.flame.msfix_hi_hz);
        eprintln!("rdo_ms={}", g.flame.rdo_ms);
        eprintln!("ms_bias={}", g.flame.ms_bias);
        eprintln!("erb_mix={}", g.flame.erb_mix);
        eprintln!("mid_boost={}", g.flame.mid_boost);
        eprintln!("lr_side_nn={}", g.flame.lr_side_nn);
        eprintln!("start_stop_fold={}", g.flame.start_stop_fold);
        eprintln!("short_rdoq={}", g.flame.short_rdoq);
        eprintln!("scfsi_polish={}", g.flame.scfsi_polish);
        eprintln!("mixed_blocks={}", g.flame.mixed_blocks);
        eprintln!("mid_env={}", g.flame.mid_env);
        eprintln!("mid_env_mode={}", g.flame.mid_env_mode);
        eprintln!("side_kappa_mid={}", g.flame.side_kappa_mid);
        eprintln!("mld_scale={}", g.flame.mld_scale);
        eprintln!("ms_pe_ratio={}", g.flame.ms_pe_ratio);
        eprintln!("w3_scale={}", g.flame.w3_scale);
    }

    let mut mp3: Vec<u8> = Vec::new();
    let mut buf = vec![0u8; 1 << 20];
    let buf_len = buf.len() as i32;
    let frames = left.len();
    let mut pos = 0;
    while pos < frames {
        let n = chunk.min(frames - pos);
        let written = lame_encode_buffer(
            g,
            &left[pos..pos + n],
            &right[pos..pos + n],
            n as i32,
            &mut buf,
            buf_len,
        );
        assert!(written >= 0, "encode error {written}");
        mp3.extend_from_slice(&buf[..written as usize]);
        pos += n;
    }
    loop {
        let written = lame_encode_flush(g, &mut buf, buf_len);
        assert!(written >= 0, "flush error {written}");
        if written == 0 {
            break;
        }
        mp3.extend_from_slice(&buf[..written as usize]);
    }
    // Patch the reserved first frame with the Xing/LAME tag, as
    // the CLI does via lame_mp3_tags_fid after flushing.
    let mut tag = vec![0u8; 4096];
    let tag_len = lame_get_lametag_frame(gfp.as_deref(), &mut tag);
    if tag_len > 0 && tag_len <= mp3.len() {
        mp3[..tag_len].copy_from_slice(&tag[..tag_len]);
    }
    assert_eq!(lame_close(&mut gfp), 0);
    std::fs::write(out, &mp3).expect("write mp3");
    println!("{} bytes", mp3.len());
}

fn main() {
    // Encoder state structs are large; run on a big-stack thread
    // (stack audit for napi integration is tracked separately).
    let child = std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(run)
        .expect("spawn");
    child.join().expect("encode thread");
}
