//! Pure-Rust port of FLAME (Forecast's modifications to the LAME MP3
//! encoder), CBR encode path. See `PORTING.md` for plan and
//! conventions, `README.md` for provenance and license
//! (LGPL-2.0-or-later, same as LAME/FLAME).
//!
//! One module per C file, same base name, for traceability during
//! the port. The public API surface will live in [`api`] once the
//! encode path is complete; until then this crate is a work in
//! progress and makes no stability promise.

// Port-faithfulness lints, allowed crate-wide with reasons:
// - C identifiers are kept verbatim (mechanical translation).
// - C float literals are kept digit-for-digit (approx_constant /
//   excessive_precision would rewrite the reference values).
// - C declaration/loop/comparison forms are kept where restructuring
//   could change FP evaluation or NaN semantics (needless_late_init,
//   needless_range_loop, manual_range_contains, manual_clamp).
// - C function signatures keep their arity (too_many_arguments).
// - C fprintf format strings are kept verbatim (print_with_newline).
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::manual_range_contains,
    clippy::manual_clamp,
    clippy::too_many_arguments,
    clippy::print_with_newline,
    // Option<&mut T> reborrows at C nullable-pointer call sites.
    clippy::needless_option_as_deref
)]

pub mod api;
pub mod bitstream;
pub mod encoder;
pub mod fft;
pub mod flame_quant;
pub mod gain_analysis;
pub mod lame;
pub mod newmdct;
pub mod presets;
pub mod psymodel;
pub mod quantize;
pub mod quantize_pvt;
pub mod reservoir;
pub mod set_get;
pub mod tables;
pub mod takehiro;
pub mod types;
pub mod util;
pub mod vbr_tag;
pub mod version;
