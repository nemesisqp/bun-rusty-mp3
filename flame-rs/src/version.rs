//! Port of `libmp3lame/version.c` (with `version.h` macros, whose
//! constants live in [`crate::types`]): version numbering for LAME.
//!
//! Deviation from the C source, forced by the `&'static str`
//! return type: the C `get_lame_version` / `get_psy_version`
//! alpha/beta branches embed `__DATE__` (and `__TIME__` / the VCS
//! revision suffix), which has no compile-time equivalent in Rust
//! without a build script. Those build stamps are omitted, so
//! `get_lame_version` returns the same string as
//! `get_lame_short_version` for this beta build. The branch
//! selection logic itself is preserved exactly.
//!
//! The version strings are literals (C macro stringification of
//! `LAME_MAJOR_VERSION` etc. has no `&'static str` equivalent);
//! the unit tests tie them to the constants in [`crate::types`]
//! so a version bump that forgets this file fails loudly.

use crate::api::LameVersion;
use crate::types::{
    LAME_ALPHA_VERSION, LAME_BETA_VERSION, LAME_MAJOR_VERSION, LAME_MINOR_VERSION,
    LAME_PATCH_VERSION, LAME_RELEASE_VERSION, LAME_URL, PSY_ALPHA_VERSION, PSY_BETA_VERSION,
    PSY_MAJOR_VERSION, PSY_MINOR_VERSION,
};

/// Port of `get_lame_version` (`version.c`): the full version
/// string, for display. See the module docs for the omitted
/// build-date deviation; for this beta build (4.1 beta 1) this is
/// `"4.1 (beta 1)"`.
pub const fn get_lame_version() -> &'static str {
    if LAME_ALPHA_VERSION {
        "4.1 (alpha 1)"
    } else if LAME_BETA_VERSION {
        "4.1 (beta 1)"
    } else if LAME_RELEASE_VERSION && LAME_PATCH_VERSION > 0 {
        "4.1.1"
    } else {
        "4.1"
    }
}

/// Port of `get_lame_short_version` (`version.c`): the version
/// string without build date/time, the form written into an
/// encoded stream. For this beta build: `"4.1 (beta 1)"`.
pub const fn get_lame_short_version() -> &'static str {
    if LAME_ALPHA_VERSION {
        "4.1 (alpha 1)"
    } else if LAME_BETA_VERSION {
        "4.1 (beta 1)"
    } else if LAME_RELEASE_VERSION && LAME_PATCH_VERSION > 0 {
        "4.1.1"
    } else {
        "4.1"
    }
}

/// Port of `get_lame_very_short_version` (`version.c`): `"LAME"`,
/// major and minor, a one-character build type (`'a'` alpha,
/// `'b'` beta, `'r'` patched release, `' '` otherwise), and the
/// patch level when non-zero. For this beta build: `"LAME4.1b1"`.
/// No guaranteed maximum length, as in C.
pub const fn get_lame_very_short_version() -> &'static str {
    // The C `P` macro (version.c, defined inside this function).
    if LAME_PATCH_VERSION > 0 {
        if LAME_ALPHA_VERSION {
            "LAME4.1a1"
        } else if LAME_BETA_VERSION {
            "LAME4.1b1"
        } else if LAME_RELEASE_VERSION {
            "LAME4.1r1"
        } else {
            "LAME4.1 1"
        }
    } else if LAME_ALPHA_VERSION {
        "LAME4.1a"
    } else if LAME_BETA_VERSION {
        "LAME4.1b"
    } else {
        // C: patched-release `P` requires patch > 0, so the
        // remaining case is the plain-release `' '`.
        "LAME4.1 "
    }
}

/// Port of `get_lame_tag_encoder_short_version` (`version.c`,
/// internal, declared in `version.h`): the encoder version string
/// written into the fixed 9-byte LAME tag field. Must start with
/// `"LAME"` and be at most 9 characters; for this beta build it
/// is `"LAME4.1b"` (7 characters).
pub const fn get_lame_tag_encoder_short_version() -> &'static str {
    if LAME_ALPHA_VERSION {
        "LAME4.1a"
    } else if LAME_BETA_VERSION {
        "LAME4.1b"
    } else if LAME_RELEASE_VERSION && LAME_PATCH_VERSION > 0 {
        "LAME4.1r"
    } else {
        "LAME4.1 "
    }
}

// Port of the `compiletime_assert` in `version.c`: the tag string
// must fit the fixed 9-byte LAME tag field. If this fails, change
// the version numbers, not the width or format of the field.
const _: () = assert!(get_lame_tag_encoder_short_version().len() <= 9);

/// Port of `get_psy_version` (`version.c`): the version string
/// for GPSYCHO, the psychoacoustic model, which versions
/// separately from LAME. For this build: `"1.0"`.
pub const fn get_psy_version() -> &'static str {
    if PSY_ALPHA_VERSION > 0 {
        "1.0 (alpha 0)"
    } else if PSY_BETA_VERSION > 0 {
        "1.0 (beta 0)"
    } else {
        "1.0"
    }
}

/// Port of `get_lame_url` (`version.c`): the URL of the LAME
/// website, `LAME_URL` from `version.h`.
pub const fn get_lame_url() -> &'static str {
    LAME_URL
}

/// Port of `get_lame_version_numerical` (`version.c`): fills
/// `lvp` with the numerical representation of the version (LAME
/// and GPSYCHO), for comparison without parsing text. `alpha` /
/// `beta` hold the patch level of an alpha/beta build and are 0
/// otherwise; `features` is retained for compatibility and always
/// empty. Every field is written, so `lvp` need not be
/// initialized first (the C NULL case cannot occur with `&mut`).
pub fn get_lame_version_numerical(lvp: &mut LameVersion) {
    // generic version
    lvp.major = LAME_MAJOR_VERSION;
    lvp.minor = LAME_MINOR_VERSION;
    if LAME_ALPHA_VERSION {
        lvp.alpha = LAME_PATCH_VERSION;
        lvp.beta = 0;
    } else if LAME_BETA_VERSION {
        lvp.alpha = 0;
        lvp.beta = LAME_PATCH_VERSION;
    } else {
        lvp.alpha = 0;
        lvp.beta = 0;
    }

    // psy version
    lvp.psy_major = PSY_MAJOR_VERSION;
    lvp.psy_minor = PSY_MINOR_VERSION;
    lvp.psy_alpha = PSY_ALPHA_VERSION;
    lvp.psy_beta = PSY_BETA_VERSION;

    // compile time features (obsolete, always empty)
    lvp.features = "";
}

/// Port of `get_lame_os_bitness` (`version.c`): the pointer width
/// this library was built for, `"32bits"` or `"64bits"`, or the
/// empty string on a target whose pointers are neither 4 nor 8
/// bytes wide.
pub const fn get_lame_os_bitness() -> &'static str {
    match core::mem::size_of::<*const ()>() {
        4 => "32bits",
        8 => "64bits",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_strings_match_version_h() {
        // 4.1 beta 1 (version.h: major 4, minor 1, type 1 = beta,
        // patch 1); psy 1.0.
        assert_eq!(get_lame_version(), "4.1 (beta 1)");
        assert_eq!(get_lame_short_version(), "4.1 (beta 1)");
        assert_eq!(get_lame_very_short_version(), "LAME4.1b1");
        assert_eq!(get_lame_tag_encoder_short_version(), "LAME4.1b");
        assert_eq!(get_psy_version(), "1.0");
        assert_eq!(get_lame_url(), "https://lame.sourceforge.io");

        // Tie the literals to the constants so a version bump in
        // types.rs that forgets this file fails here.
        assert_eq!(
            get_lame_short_version(),
            format!(
                "{}.{} (beta {})",
                LAME_MAJOR_VERSION, LAME_MINOR_VERSION, LAME_PATCH_VERSION
            )
        );
        assert_eq!(
            get_psy_version(),
            format!("{}.{}", PSY_MAJOR_VERSION, PSY_MINOR_VERSION)
        );
        assert_eq!(get_lame_url(), LAME_URL);
    }

    #[test]
    fn tag_version_fits_nine_byte_field() {
        let tag = get_lame_tag_encoder_short_version();
        assert!(tag.starts_with("LAME"));
        assert!(tag.len() <= 9);
    }

    #[test]
    fn version_numerical_values() {
        let mut v = LameVersion::default();
        get_lame_version_numerical(&mut v);
        assert_eq!(v.major, 4);
        assert_eq!(v.minor, 1);
        assert_eq!(v.alpha, 0);
        assert_eq!(v.beta, 1);
        assert_eq!(v.psy_major, 1);
        assert_eq!(v.psy_minor, 0);
        assert_eq!(v.psy_alpha, 0);
        assert_eq!(v.psy_beta, 0);
        assert_eq!(v.features, "");
    }

    #[test]
    fn os_bitness_matches_pointer_width() {
        let expected = match core::mem::size_of::<*const ()>() {
            4 => "32bits",
            8 => "64bits",
            _ => "",
        };
        assert_eq!(get_lame_os_bitness(), expected);
    }
}
