//! Encode on threads with bounded stacks to audit worst-case
//! stack usage of the encode path (napi calls run on the JS
//! main thread / libuv pool threads).
use flame_rs::api::VbrMode;
use flame_rs::lame::{lame_close, lame_encode_buffer, lame_encode_flush, lame_init, lame_init_params};
use flame_rs::set_get::{lame_set_VBR, lame_set_brate, lame_set_in_samplerate, lame_set_num_channels};

fn encode() {
    let mut gfp = lame_init();
    let g = gfp.as_deref_mut().expect("init");
    lame_set_num_channels(g, 2);
    lame_set_in_samplerate(g, 44100);
    lame_set_brate(g, 64);
    lame_set_VBR(g, VbrMode::vbr_off);
    assert_eq!(lame_init_params(g), 0);
    let n = 44100 * 3;
    let mut l = vec![0i16; n];
    let mut r = vec![0i16; n];
    for i in 0..n {
        l[i] = ((i as f64 * 0.11).sin() * 20000.0) as i16;
        r[i] = ((i as f64 * 0.073).sin() * 18000.0) as i16;
    }
    let mut buf = vec![0u8; 1 << 20];
    let buf_len = buf.len() as i32;
    let mut total = 0i32;
    let mut pos = 0;
    while pos < n {
        let c = 4096.min(n - pos);
        let w = lame_encode_buffer(g, &l[pos..pos + c], &r[pos..pos + c], c as i32, &mut buf, buf_len);
        assert!(w >= 0);
        total += w;
        pos += c;
    }
    loop {
        let w = lame_encode_flush(g, &mut buf, buf_len);
        assert!(w >= 0);
        if w == 0 { break; }
        total += w;
    }
    assert_eq!(lame_close(&mut gfp), 0);
    println!("encoded {total} bytes");
}

fn main() {
    for kb in [8192usize, 4096, 2048, 1024, 512] {
        let child = std::thread::Builder::new()
            .stack_size(kb << 10)
            .spawn(encode)
            .expect("spawn");
        match child.join() {
            Ok(()) => println!("stack {kb} KiB: OK"),
            Err(_) => println!("stack {kb} KiB: FAILED (panic/overflow)"),
        }
    }
}
