//! Public types from `include/lame.h` (FLAME fork of LAME 4.1 beta 1).
//!
//! Only the types the internal headers reference live here; the
//! function API is ported in the `lame`/`set_get` modules. Enum
//! variant names are identical to C for mechanical translation.

use crate::types::LameGlobalStruct;

/// Port of `lame_report_function` (lame.h). The C callback receives a
/// printf format plus `va_list`; the port formats first and passes
/// the finished message, so no variadic FFI type is needed.
pub type LameReportFunction = fn(&str);

/// Port of `DEPRECATED_OR_OBSOLETE_CODE_REMOVED` (lame.h).
pub const DEPRECATED_OR_OBSOLETE_CODE_REMOVED: i32 = 1;

/// Port of `enum vbr_mode_e` / `vbr_mode` (lame.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum VbrMode {
    #[default]
    vbr_off = 0,
    vbr_mt = 1,
    vbr_rh = 2,
    vbr_abr = 3,
    vbr_mtrh = 4,
    vbr_max_indicator = 5,
}

/// Port of the C alias `vbr_default = vbr_mtrh` (lame.h); Rust enums
/// cannot repeat a discriminant, so the alias is a constant.
#[allow(non_upper_case_globals)]
pub const vbr_default: VbrMode = VbrMode::vbr_mtrh;

/// Port of `enum MPEG_mode_e` / `MPEG_mode` (lame.h). `Default` is
/// the C calloc value 0 (`STEREO`), not the semantic default
/// `NOT_SET`, matching how the C struct is zero-initialised before
/// `lame_init` fills it in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum MpegMode {
    #[default]
    STEREO = 0,
    JOINT_STEREO = 1,
    DUAL_CHANNEL = 2,
    MONO = 3,
    NOT_SET = 4,
    MAX_INDICATOR = 5,
}

/// Port of `enum Padding_type_e` / `Padding_type` (lame.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum PaddingType {
    #[default]
    PAD_NO = 0,
    PAD_ALL = 1,
    PAD_ADJUST = 2,
    PAD_MAX_INDICATOR = 3,
}

/// Port of `enum preset_mode_e` / `preset_mode` (lame.h). The
/// duplicate `VBR_xx` spellings are constants below the enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum PresetMode {
    ABR_8 = 8,
    ABR_320 = 320,
    V9 = 410,
    V8 = 420,
    V7 = 430,
    V6 = 440,
    V5 = 450,
    V4 = 460,
    V3 = 470,
    V2 = 480,
    V1 = 490,
    V0 = 500,
    R3MIX = 1000,
    STANDARD = 1001,
    EXTREME = 1002,
    INSANE = 1003,
    STANDARD_FAST = 1004,
    EXTREME_FAST = 1005,
    MEDIUM = 1006,
    MEDIUM_FAST = 1007,
}

/// C alias `VBR_10 = V9` (lame.h).
pub const VBR_10: PresetMode = PresetMode::V9;
/// C alias `VBR_20 = V8` (lame.h).
pub const VBR_20: PresetMode = PresetMode::V8;
/// C alias `VBR_30 = V7` (lame.h).
pub const VBR_30: PresetMode = PresetMode::V7;
/// C alias `VBR_40 = V6` (lame.h).
pub const VBR_40: PresetMode = PresetMode::V6;
/// C alias `VBR_50 = V5` (lame.h).
pub const VBR_50: PresetMode = PresetMode::V5;
/// C alias `VBR_60 = V4` (lame.h).
pub const VBR_60: PresetMode = PresetMode::V4;
/// C alias `VBR_70 = V3` (lame.h).
pub const VBR_70: PresetMode = PresetMode::V3;
/// C alias `VBR_80 = V2` (lame.h).
pub const VBR_80: PresetMode = PresetMode::V2;
/// C alias `VBR_90 = V1` (lame.h).
pub const VBR_90: PresetMode = PresetMode::V1;
/// C alias `VBR_100 = V0` (lame.h).
pub const VBR_100: PresetMode = PresetMode::V0;

/// Port of `enum asm_optimizations_e` / `asm_optimizations` (lame.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum AsmOptimizations {
    MMX = 1,
    AMD_3DNOW = 2,
    SSE = 3,
    AVX2 = 4,
}

/// Port of `enum Psy_model_e` / `Psy_model` (lame.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum PsyModel {
    PSY_GPSYCHO = 1,
    PSY_NSPSYTUNE = 2,
}

/// Port of `enum buffer_constraint_e` / `buffer_constraint` (lame.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum BufferConstraint {
    #[default]
    MDB_DEFAULT = 0,
    MDB_STRICT_ISO = 1,
    MDB_MAXIMUM = 2,
}

/// Port of `lame_global_flags` (lame.h): alias of
/// `struct lame_global_struct`, defined in `types`
/// (lame_global_flags.h).
pub type LameGlobalFlags = LameGlobalStruct;

/// Port of `lame_t` (lame.h): owning handle to the global flags.
pub type LameT = Option<Box<LameGlobalFlags>>;

/// Port of `LAME_FLAME_LOOKAHEAD_FRAMES` (lame.h).
pub const LAME_FLAME_LOOKAHEAD_FRAMES: i32 = 48;
/// Port of `LAME_FLAME_FLUSH_BUFFER_SIZE` (lame.h).
pub const LAME_FLAME_FLUSH_BUFFER_SIZE: i32 = 7200 + LAME_FLAME_LOOKAHEAD_FRAMES * 1441;

/// Port of `lame_version_t` (lame.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LameVersion {
    pub major: i32,
    pub minor: i32,
    pub alpha: i32,
    pub beta: i32,
    pub psy_major: i32,
    pub psy_minor: i32,
    pub psy_alpha: i32,
    pub psy_beta: i32,
    /// C `const char *features`, retained for compatibility and
    /// always empty; a static string replaces the pointer.
    pub features: &'static str,
}

/// Port of `struct hip_global_struct` (lame.h). Opaque: the decoder
/// is outside this port's scope (see PORTING.md), so the type exists
/// only so `LameInternalFlags::hip` has the C shape.
#[derive(Debug, Clone, Copy, Default)]
pub struct HipGlobalStruct;

/// Port of `hip_global_flags` (lame.h).
pub type HipGlobalFlags = HipGlobalStruct;

/// Port of `hip_t` (lame.h): owning handle, `None` for C NULL.
pub type HipT = Option<Box<HipGlobalFlags>>;

/// Port of `struct plotting_data` (lame.h). Opaque: the frame
/// analyzer is outside this port's scope (see PORTING.md).
#[derive(Debug, Clone, Copy, Default)]
pub struct PlottingData;

/// Port of `mp3data_struct` (lame.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mp3dataStruct {
    pub header_parsed: i32,
    pub stereo: i32,
    pub samplerate: i32,
    pub bitrate: i32,
    pub mode: i32,
    pub mode_ext: i32,
    pub framesize: i32,
    /// C `unsigned long` (LP64 in the reference build).
    pub nsamp: u64,
    pub totalframes: i32,
    pub framenum: i32,
}

/// Port of `LAME_MAXID3V2PADDING` (lame.h).
pub const LAME_MAXID3V2PADDING: i32 = 128000;
/// Port of `LAME_MAXALBUMART` (lame.h).
pub const LAME_MAXALBUMART: i32 = 128 * 1024;
/// Port of `LAME_MAXMP3BUFFER` (lame.h).
pub const LAME_MAXMP3BUFFER: i32 = 16384 + LAME_MAXALBUMART;

/// Port of `lame_errorcodes_t` (lame.h). The duplicate
/// `LAME_NOERROR = 0` is a constant below the enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum LameErrorcodes {
    #[default]
    LAME_OKAY = 0,
    LAME_GENERICERROR = -1,
    LAME_NOMEM = -10,
    LAME_BADBITRATE = -11,
    LAME_BADSAMPFREQ = -12,
    LAME_INTERNALERROR = -13,
    LAME_BADINPUTDATA = -14,
    FRONTEND_READERROR = -80,
    FRONTEND_WRITEERROR = -81,
    FRONTEND_FILETOOLARGE = -82,
}

/// C alias `LAME_NOERROR = LAME_OKAY` (lame.h).
pub const LAME_NOERROR: LameErrorcodes = LameErrorcodes::LAME_OKAY;
