//! Port of `libmp3lame/tables.c` (+ declarations in `tables.h`):
//! MPEG Layer III Huffman code tables, bitrate/sample-rate tables
//! and the scfsi band table. Copyright (c) 1999 Albert L Faber;
//! LGPL-2.0-or-later, same as the C source.
//!
//! Transcription notes: table contents and row layout are copied
//! digit for digit from the C initializers (`#[rustfmt::skip]`
//! keeps the C rows so a reviewer can diff against tables.c).
//! C `NULL` table/hlen pointers become empty slices. `int` becomes
//! `i32`, `unsigned int` becomes `u32`.

// Table/constant names are identical to C (PORTING.md traceability),
// not SCREAMING_SNAKE_CASE.
#![allow(non_upper_case_globals)]

use crate::types::{Huffcodetab, HTN};

/// Port of `t1HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t1HB: [u16; 4] = [
    1, 1,
    1, 0,
];

/// Port of `t2HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t2HB: [u16; 9] = [
    1, 2, 1,
    3, 1, 1,
    3, 2, 0,
];

/// Port of `t3HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t3HB: [u16; 9] = [
    3, 2, 1,
    1, 1, 1,
    3, 2, 0,
];

/// Port of `t5HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t5HB: [u16; 16] = [
    1, 2, 6, 5,
    3, 1, 4, 4,
    7, 5, 7, 1,
    6, 1, 1, 0,
];

/// Port of `t6HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t6HB: [u16; 16] = [
    7, 3, 5, 1,
    6, 2, 3, 2,
    5, 4, 4, 1,
    3, 3, 2, 0,
];

/// Port of `t7HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t7HB: [u16; 36] = [
    1, 2, 10, 19, 16, 10,
    3, 3, 7, 10, 5, 3,
    11, 4, 13, 17, 8, 4,
    12, 11, 18, 15, 11, 2,
    7, 6, 9, 14, 3, 1,
    6, 4, 5, 3, 2, 0,
];

/// Port of `t8HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t8HB: [u16; 36] = [
    3, 4, 6, 18, 12, 5,
    5, 1, 2, 16, 9, 3,
    7, 3, 5, 14, 7, 3,
    19, 17, 15, 13, 10, 4,
    13, 5, 8, 11, 5, 1,
    12, 4, 4, 1, 1, 0,
];

/// Port of `t9HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t9HB: [u16; 36] = [
    7, 5, 9, 14, 15, 7,
    6, 4, 5, 5, 6, 7,
    7, 6, 8, 8, 8, 5,
    15, 6, 9, 10, 5, 1,
    11, 7, 9, 6, 4, 1,
    14, 4, 6, 2, 6, 0,
];

/// Port of `t10HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t10HB: [u16; 64] = [
    1, 2, 10, 23, 35, 30, 12, 17,
    3, 3, 8, 12, 18, 21, 12, 7,
    11, 9, 15, 21, 32, 40, 19, 6,
    14, 13, 22, 34, 46, 23, 18, 7,
    20, 19, 33, 47, 27, 22, 9, 3,
    31, 22, 41, 26, 21, 20, 5, 3,
    14, 13, 10, 11, 16, 6, 5, 1,
    9, 8, 7, 8, 4, 4, 2, 0,
];

/// Port of `t11HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t11HB: [u16; 64] = [
    3, 4, 10, 24, 34, 33, 21, 15,
    5, 3, 4, 10, 32, 17, 11, 10,
    11, 7, 13, 18, 30, 31, 20, 5,
    25, 11, 19, 59, 27, 18, 12, 5,
    35, 33, 31, 58, 30, 16, 7, 5,
    28, 26, 32, 19, 17, 15, 8, 14,
    14, 12, 9, 13, 14, 9, 4, 1,
    11, 4, 6, 6, 6, 3, 2, 0,
];

/// Port of `t12HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t12HB: [u16; 64] = [
    9, 6, 16, 33, 41, 39, 38, 26,
    7, 5, 6, 9, 23, 16, 26, 11,
    17, 7, 11, 14, 21, 30, 10, 7,
    17, 10, 15, 12, 18, 28, 14, 5,
    32, 13, 22, 19, 18, 16, 9, 5,
    40, 17, 31, 29, 17, 13, 4, 2,
    27, 12, 11, 15, 10, 7, 4, 1,
    27, 12, 8, 12, 6, 3, 1, 0,
];

/// Port of `t13HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t13HB: [u16; 256] = [
    1, 5, 14, 21, 34, 51, 46, 71, 42, 52, 68, 52, 67, 44, 43, 19,
    3, 4, 12, 19, 31, 26, 44, 33, 31, 24, 32, 24, 31, 35, 22, 14,
    15, 13, 23, 36, 59, 49, 77, 65, 29, 40, 30, 40, 27, 33, 42, 16,
    22, 20, 37, 61, 56, 79, 73, 64, 43, 76, 56, 37, 26, 31, 25, 14,
    35, 16, 60, 57, 97, 75, 114, 91, 54, 73, 55, 41, 48, 53, 23, 24,
    58, 27, 50, 96, 76, 70, 93, 84, 77, 58, 79, 29, 74, 49, 41, 17,
    47, 45, 78, 74, 115, 94, 90, 79, 69, 83, 71, 50, 59, 38, 36, 15,
    72, 34, 56, 95, 92, 85, 91, 90, 86, 73, 77, 65, 51, 44, 43, 42,
    43, 20, 30, 44, 55, 78, 72, 87, 78, 61, 46, 54, 37, 30, 20, 16,
    53, 25, 41, 37, 44, 59, 54, 81, 66, 76, 57, 54, 37, 18, 39, 11,
    35, 33, 31, 57, 42, 82, 72, 80, 47, 58, 55, 21, 22, 26, 38, 22,
    53, 25, 23, 38, 70, 60, 51, 36, 55, 26, 34, 23, 27, 14, 9, 7,
    34, 32, 28, 39, 49, 75, 30, 52, 48, 40, 52, 28, 18, 17, 9, 5,
    45, 21, 34, 64, 56, 50, 49, 45, 31, 19, 12, 15, 10, 7, 6, 3,
    48, 23, 20, 39, 36, 35, 53, 21, 16, 23, 13, 10, 6, 1, 4, 2,
    16, 15, 17, 27, 25, 20, 29, 11, 17, 12, 16, 8, 1, 1, 0, 1,
];

/// Port of `t15HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t15HB: [u16; 256] = [
    7, 12, 18, 53, 47, 76, 124, 108, 89, 123, 108, 119, 107, 81, 122, 63,
    13, 5, 16, 27, 46, 36, 61, 51, 42, 70, 52, 83, 65, 41, 59, 36,
    19, 17, 15, 24, 41, 34, 59, 48, 40, 64, 50, 78, 62, 80, 56, 33,
    29, 28, 25, 43, 39, 63, 55, 93, 76, 59, 93, 72, 54, 75, 50, 29,
    52, 22, 42, 40, 67, 57, 95, 79, 72, 57, 89, 69, 49, 66, 46, 27,
    77, 37, 35, 66, 58, 52, 91, 74, 62, 48, 79, 63, 90, 62, 40, 38,
    125, 32, 60, 56, 50, 92, 78, 65, 55, 87, 71, 51, 73, 51, 70, 30,
    109, 53, 49, 94, 88, 75, 66, 122, 91, 73, 56, 42, 64, 44, 21, 25,
    90, 43, 41, 77, 73, 63, 56, 92, 77, 66, 47, 67, 48, 53, 36, 20,
    71, 34, 67, 60, 58, 49, 88, 76, 67, 106, 71, 54, 38, 39, 23, 15,
    109, 53, 51, 47, 90, 82, 58, 57, 48, 72, 57, 41, 23, 27, 62, 9,
    86, 42, 40, 37, 70, 64, 52, 43, 70, 55, 42, 25, 29, 18, 11, 11,
    118, 68, 30, 55, 50, 46, 74, 65, 49, 39, 24, 16, 22, 13, 14, 7,
    91, 44, 39, 38, 34, 63, 52, 45, 31, 52, 28, 19, 14, 8, 9, 3,
    123, 60, 58, 53, 47, 43, 32, 22, 37, 24, 17, 12, 15, 10, 2, 1,
    71, 37, 34, 30, 28, 20, 17, 26, 21, 16, 10, 6, 8, 6, 2, 0,
];

/// Port of `t16HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t16HB: [u16; 256] = [
    1, 5, 14, 44, 74, 63, 110, 93, 172, 149, 138, 242, 225, 195, 376, 17,
    3, 4, 12, 20, 35, 62, 53, 47, 83, 75, 68, 119, 201, 107, 207, 9,
    15, 13, 23, 38, 67, 58, 103, 90, 161, 72, 127, 117, 110, 209, 206, 16,
    45, 21, 39, 69, 64, 114, 99, 87, 158, 140, 252, 212, 199, 387, 365, 26,
    75, 36, 68, 65, 115, 101, 179, 164, 155, 264, 246, 226, 395, 382, 362, 9,
    66, 30, 59, 56, 102, 185, 173, 265, 142, 253, 232, 400, 388, 378, 445, 16,
    111, 54, 52, 100, 184, 178, 160, 133, 257, 244, 228, 217, 385, 366, 715, 10,
    98, 48, 91, 88, 165, 157, 148, 261, 248, 407, 397, 372, 380, 889, 884, 8,
    85, 84, 81, 159, 156, 143, 260, 249, 427, 401, 392, 383, 727, 713, 708, 7,
    154, 76, 73, 141, 131, 256, 245, 426, 406, 394, 384, 735, 359, 710, 352, 11,
    139, 129, 67, 125, 247, 233, 229, 219, 393, 743, 737, 720, 885, 882, 439, 4,
    243, 120, 118, 115, 227, 223, 396, 746, 742, 736, 721, 712, 706, 223, 436, 6,
    202, 224, 222, 218, 216, 389, 386, 381, 364, 888, 443, 707, 440, 437, 1728, 4,
    747, 211, 210, 208, 370, 379, 734, 723, 714, 1735, 883, 877, 876, 3459, 865, 2,
    377, 369, 102, 187, 726, 722, 358, 711, 709, 866, 1734, 871, 3458, 870, 434, 0,
    12, 10, 7, 11, 10, 17, 11, 9, 13, 12, 10, 7, 5, 3, 1, 3,
];

/// Port of `t24HB` (tables.c): Huffman codewords, file-local in C.
#[rustfmt::skip]
const t24HB: [u16; 256] = [
    15, 13, 46, 80, 146, 262, 248, 434, 426, 669, 653, 649, 621, 517, 1032, 88,
    14, 12, 21, 38, 71, 130, 122, 216, 209, 198, 327, 345, 319, 297, 279, 42,
    47, 22, 41, 74, 68, 128, 120, 221, 207, 194, 182, 340, 315, 295, 541, 18,
    81, 39, 75, 70, 134, 125, 116, 220, 204, 190, 178, 325, 311, 293, 271, 16,
    147, 72, 69, 135, 127, 118, 112, 210, 200, 188, 352, 323, 306, 285, 540, 14,
    263, 66, 129, 126, 119, 114, 214, 202, 192, 180, 341, 317, 301, 281, 262, 12,
    249, 123, 121, 117, 113, 215, 206, 195, 185, 347, 330, 308, 291, 272, 520, 10,
    435, 115, 111, 109, 211, 203, 196, 187, 353, 332, 313, 298, 283, 531, 381, 17,
    427, 212, 208, 205, 201, 193, 186, 177, 169, 320, 303, 286, 268, 514, 377, 16,
    335, 199, 197, 191, 189, 181, 174, 333, 321, 305, 289, 275, 521, 379, 371, 11,
    668, 184, 183, 179, 175, 344, 331, 314, 304, 290, 277, 530, 383, 373, 366, 10,
    652, 346, 171, 168, 164, 318, 309, 299, 287, 276, 263, 513, 375, 368, 362, 6,
    648, 322, 316, 312, 307, 302, 292, 284, 269, 261, 512, 376, 370, 364, 359, 4,
    620, 300, 296, 294, 288, 282, 273, 266, 515, 380, 374, 369, 365, 361, 357, 2,
    1033, 280, 278, 274, 267, 264, 259, 382, 378, 372, 367, 363, 360, 358, 356, 0,
    43, 20, 19, 17, 15, 13, 11, 9, 7, 6, 4, 7, 5, 3, 1, 3,
];

/// Port of `t32HB` (tables.c): Huffman codewords, file-local in C.
#[allow(clippy::identity_op)] // C form kept: value op sign-bit count
#[rustfmt::skip]
const t32HB: [u16; 16] = [
    1 << 0, 5 << 1, 4 << 1, 5 << 2, 6 << 1, 5 << 2, 4 << 2, 4 << 3,
    7 << 1, 3 << 2, 6 << 2, 0 << 3, 7 << 2, 2 << 3, 3 << 3, 1 << 4,
];

/// Port of `t33HB` (tables.c): Huffman codewords, file-local in C.
#[allow(clippy::identity_op)] // C form kept: value op sign-bit count
#[rustfmt::skip]
const t33HB: [u16; 16] = [
    15 << 0, 14 << 1, 13 << 1, 12 << 2, 11 << 1, 10 << 2, 9 << 2, 8 << 3,
    7 << 1, 6 << 2, 5 << 2, 4 << 3, 3 << 2, 2 << 3, 1 << 3, 0 << 4,
];

/// Port of `t1l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t1l: [u8; 4] = [
    1, 4,
    3, 5,
];

/// Port of `t2l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t2l: [u8; 9] = [
    1, 4, 7,
    4, 5, 7,
    6, 7, 8,
];

/// Port of `t3l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t3l: [u8; 9] = [
    2, 3, 7,
    4, 4, 7,
    6, 7, 8,
];

/// Port of `t5l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t5l: [u8; 16] = [
    1, 4, 7, 8,
    4, 5, 8, 9,
    7, 8, 9, 10,
    8, 8, 9, 10,
];

/// Port of `t6l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t6l: [u8; 16] = [
    3, 4, 6, 8,
    4, 4, 6, 7,
    5, 6, 7, 8,
    7, 7, 8, 9,
];

/// Port of `t7l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t7l: [u8; 36] = [
    1, 4, 7, 9, 9, 10,
    4, 6, 8, 9, 9, 10,
    7, 7, 9, 10, 10, 11,
    8, 9, 10, 11, 11, 11,
    8, 9, 10, 11, 11, 12,
    9, 10, 11, 12, 12, 12,
];

/// Port of `t8l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t8l: [u8; 36] = [
    2, 4, 7, 9, 9, 10,
    4, 4, 6, 10, 10, 10,
    7, 6, 8, 10, 10, 11,
    9, 10, 10, 11, 11, 12,
    9, 9, 10, 11, 12, 12,
    10, 10, 11, 11, 13, 13,
];

/// Port of `t9l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t9l: [u8; 36] = [
    3, 4, 6, 7, 9, 10,
    4, 5, 6, 7, 8, 10,
    5, 6, 7, 8, 9, 10,
    7, 7, 8, 9, 9, 10,
    8, 8, 9, 9, 10, 11,
    9, 9, 10, 10, 11, 11,
];

/// Port of `t10l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t10l: [u8; 64] = [
    1, 4, 7, 9, 10, 10, 10, 11,
    4, 6, 8, 9, 10, 11, 10, 10,
    7, 8, 9, 10, 11, 12, 11, 11,
    8, 9, 10, 11, 12, 12, 11, 12,
    9, 10, 11, 12, 12, 12, 12, 12,
    10, 11, 12, 12, 13, 13, 12, 13,
    9, 10, 11, 12, 12, 12, 13, 13,
    10, 10, 11, 12, 12, 13, 13, 13,
];

/// Port of `t11l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t11l: [u8; 64] = [
    2, 4, 6, 8, 9, 10, 9, 10,
    4, 5, 6, 8, 10, 10, 9, 10,
    6, 7, 8, 9, 10, 11, 10, 10,
    8, 8, 9, 11, 10, 12, 10, 11,
    9, 10, 10, 11, 11, 12, 11, 12,
    9, 10, 11, 12, 12, 13, 12, 13,
    9, 9, 9, 10, 11, 12, 12, 12,
    9, 9, 10, 11, 12, 12, 12, 12,
];

/// Port of `t12l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t12l: [u8; 64] = [
    4, 4, 6, 8, 9, 10, 10, 10,
    4, 5, 6, 7, 9, 9, 10, 10,
    6, 6, 7, 8, 9, 10, 9, 10,
    7, 7, 8, 8, 9, 10, 10, 10,
    8, 8, 9, 9, 10, 10, 10, 11,
    9, 9, 10, 10, 10, 11, 10, 11,
    9, 9, 9, 10, 10, 11, 11, 12,
    10, 10, 10, 11, 11, 11, 11, 12,
];

/// Port of `t13l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t13l: [u8; 256] = [
    1, 5, 7, 8, 9, 10, 10, 11, 10, 11, 12, 12, 13, 13, 14, 14,
    4, 6, 8, 9, 10, 10, 11, 11, 11, 11, 12, 12, 13, 14, 14, 14,
    7, 8, 9, 10, 11, 11, 12, 12, 11, 12, 12, 13, 13, 14, 15, 15,
    8, 9, 10, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 15, 15,
    9, 9, 11, 11, 12, 12, 13, 13, 12, 13, 13, 14, 14, 15, 15, 16,
    10, 10, 11, 12, 12, 12, 13, 13, 13, 13, 14, 13, 15, 15, 16, 16,
    10, 11, 12, 12, 13, 13, 13, 13, 13, 14, 14, 14, 15, 15, 16, 16,
    11, 11, 12, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 16, 18, 18,
    10, 10, 11, 12, 12, 13, 13, 14, 14, 14, 14, 15, 15, 16, 17, 17,
    11, 11, 12, 12, 13, 13, 13, 15, 14, 15, 15, 16, 16, 16, 18, 17,
    11, 12, 12, 13, 13, 14, 14, 15, 14, 15, 16, 15, 16, 17, 18, 19,
    12, 12, 12, 13, 14, 14, 14, 14, 15, 15, 15, 16, 17, 17, 17, 18,
    12, 13, 13, 14, 14, 15, 14, 15, 16, 16, 17, 17, 17, 18, 18, 18,
    13, 13, 14, 15, 15, 15, 16, 16, 16, 16, 16, 17, 18, 17, 18, 18,
    14, 14, 14, 15, 15, 15, 17, 16, 16, 19, 17, 17, 17, 19, 18, 18,
    13, 14, 15, 16, 16, 16, 17, 16, 17, 17, 18, 18, 21, 20, 21, 18,
];

/// Port of `t15l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t15l: [u8; 256] = [
    3, 5, 6, 8, 8, 9, 10, 10, 10, 11, 11, 12, 12, 12, 13, 14,
    5, 5, 7, 8, 9, 9, 10, 10, 10, 11, 11, 12, 12, 12, 13, 13,
    6, 7, 7, 8, 9, 9, 10, 10, 10, 11, 11, 12, 12, 13, 13, 13,
    7, 8, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13,
    8, 8, 9, 9, 10, 10, 11, 11, 11, 11, 12, 12, 12, 13, 13, 13,
    9, 9, 9, 10, 10, 10, 11, 11, 11, 11, 12, 12, 13, 13, 13, 14,
    10, 9, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 13, 13, 14, 14,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 13, 14,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 14, 14, 14,
    10, 10, 11, 11, 11, 11, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14,
    11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 13, 13, 14, 15, 14,
    11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 15,
    12, 12, 11, 12, 12, 12, 13, 13, 13, 13, 13, 13, 14, 14, 15, 15,
    12, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 14, 15, 15,
    13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 14, 15,
    13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 15, 15, 15, 15,
];

/// Port of `t16_5l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t16_5l: [u8; 256] = [
    1, 5, 7, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 11,
    4, 6, 8, 9, 10, 11, 11, 11, 12, 12, 12, 13, 14, 13, 14, 11,
    7, 8, 9, 10, 11, 11, 12, 12, 13, 12, 13, 13, 13, 14, 14, 12,
    9, 9, 10, 11, 11, 12, 12, 12, 13, 13, 14, 14, 14, 15, 15, 13,
    10, 10, 11, 11, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 12,
    10, 10, 11, 11, 12, 13, 13, 14, 13, 14, 14, 15, 15, 15, 16, 13,
    11, 11, 11, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 16, 13,
    11, 11, 12, 12, 13, 13, 13, 14, 14, 15, 15, 15, 15, 17, 17, 13,
    11, 12, 12, 13, 13, 13, 14, 14, 15, 15, 15, 15, 16, 16, 16, 13,
    12, 12, 12, 13, 13, 14, 14, 15, 15, 15, 15, 16, 15, 16, 15, 14,
    12, 13, 12, 13, 14, 14, 14, 14, 15, 16, 16, 16, 17, 17, 16, 13,
    13, 13, 13, 13, 14, 14, 15, 16, 16, 16, 16, 16, 16, 15, 16, 14,
    13, 14, 14, 14, 14, 15, 15, 15, 15, 17, 16, 16, 16, 16, 18, 14,
    15, 14, 14, 14, 15, 15, 16, 16, 16, 18, 17, 17, 17, 19, 17, 14,
    14, 15, 13, 14, 16, 16, 15, 16, 16, 17, 18, 17, 19, 17, 16, 14,
    11, 11, 11, 12, 12, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 12,
];

/// Port of `t16l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t16l: [u8; 256] = [
    1, 5, 7, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 10,
    4, 6, 8, 9, 10, 11, 11, 11, 12, 12, 12, 13, 14, 13, 14, 10,
    7, 8, 9, 10, 11, 11, 12, 12, 13, 12, 13, 13, 13, 14, 14, 11,
    9, 9, 10, 11, 11, 12, 12, 12, 13, 13, 14, 14, 14, 15, 15, 12,
    10, 10, 11, 11, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 11,
    10, 10, 11, 11, 12, 13, 13, 14, 13, 14, 14, 15, 15, 15, 16, 12,
    11, 11, 11, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 16, 12,
    11, 11, 12, 12, 13, 13, 13, 14, 14, 15, 15, 15, 15, 17, 17, 12,
    11, 12, 12, 13, 13, 13, 14, 14, 15, 15, 15, 15, 16, 16, 16, 12,
    12, 12, 12, 13, 13, 14, 14, 15, 15, 15, 15, 16, 15, 16, 15, 13,
    12, 13, 12, 13, 14, 14, 14, 14, 15, 16, 16, 16, 17, 17, 16, 12,
    13, 13, 13, 13, 14, 14, 15, 16, 16, 16, 16, 16, 16, 15, 16, 13,
    13, 14, 14, 14, 14, 15, 15, 15, 15, 17, 16, 16, 16, 16, 18, 13,
    15, 14, 14, 14, 15, 15, 16, 16, 16, 18, 17, 17, 17, 19, 17, 13,
    14, 15, 13, 14, 16, 16, 15, 16, 16, 17, 18, 17, 19, 17, 16, 13,
    10, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 10,
];

/// Port of `t24l` (tables.c): Huffman code lengths, file-local in C.
#[rustfmt::skip]
const t24l: [u8; 256] = [
    4, 5, 7, 8, 9, 10, 10, 11, 11, 12, 12, 12, 12, 12, 13, 10,
    5, 6, 7, 8, 9, 10, 10, 11, 11, 11, 12, 12, 12, 12, 12, 10,
    7, 7, 8, 9, 9, 10, 10, 11, 11, 11, 11, 12, 12, 12, 13, 9,
    8, 8, 9, 9, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 9,
    9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 12, 12, 12, 12, 13, 9,
    10, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12, 9,
    10, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 9,
    11, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 10,
    11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 10,
    11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 13, 10,
    12, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 10,
    12, 12, 11, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 10,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 10,
    12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 10,
    13, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 10,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 6,
];

/// Port of `t32l` (tables.h/tables.c): count1 table 32 code lengths
/// (sign bits included, hence the `a + b` form kept from C).
#[allow(clippy::identity_op)] // C form kept: value op sign-bit count
#[rustfmt::skip]
pub const t32l: [u8; 16] = [
    1 + 0, 4 + 1, 4 + 1, 5 + 2, 4 + 1, 6 + 2, 5 + 2, 6 + 3,
    4 + 1, 5 + 2, 5 + 2, 6 + 3, 5 + 2, 6 + 3, 6 + 3, 6 + 4,
];

/// Port of `t33l` (tables.h/tables.c): count1 table 33 code lengths
/// (sign bits included, hence the `a + b` form kept from C).
#[allow(clippy::identity_op)] // C form kept: value op sign-bit count
#[rustfmt::skip]
pub const t33l: [u8; 16] = [
    4 + 0, 4 + 1, 4 + 1, 4 + 2, 4 + 1, 4 + 2, 4 + 2, 4 + 3,
    4 + 1, 4 + 2, 4 + 2, 4 + 3, 4 + 2, 4 + 3, 4 + 3, 4 + 4,
];

/// Port of `ht[HTN]` (tables.h/tables.c): array of all Huffman code
/// table headers; 0..31 are Huffman code tables 0..31, 32 and 33
/// are the count1 tables. Tables 0 and 4 are unused (empty slices,
/// C `NULL`); table 14 has code lengths but no codewords of its
/// own — see [`resolve_huffman_table`].
#[rustfmt::skip]
pub const ht: [Huffcodetab; HTN] = [
    // xlen, linmax, table, hlen
    Huffcodetab { xlen: 0, linmax: 0, table: &[], hlen: &[] }, // 0
    Huffcodetab { xlen: 2, linmax: 0, table: &t1HB, hlen: &t1l }, // 1
    Huffcodetab { xlen: 3, linmax: 0, table: &t2HB, hlen: &t2l }, // 2
    Huffcodetab { xlen: 3, linmax: 0, table: &t3HB, hlen: &t3l }, // 3
    Huffcodetab { xlen: 0, linmax: 0, table: &[], hlen: &[] }, // 4
    Huffcodetab { xlen: 4, linmax: 0, table: &t5HB, hlen: &t5l }, // 5
    Huffcodetab { xlen: 4, linmax: 0, table: &t6HB, hlen: &t6l }, // 6
    Huffcodetab { xlen: 6, linmax: 0, table: &t7HB, hlen: &t7l }, // 7
    Huffcodetab { xlen: 6, linmax: 0, table: &t8HB, hlen: &t8l }, // 8
    Huffcodetab { xlen: 6, linmax: 0, table: &t9HB, hlen: &t9l }, // 9
    Huffcodetab { xlen: 8, linmax: 0, table: &t10HB, hlen: &t10l }, // 10
    Huffcodetab { xlen: 8, linmax: 0, table: &t11HB, hlen: &t11l }, // 11
    Huffcodetab { xlen: 8, linmax: 0, table: &t12HB, hlen: &t12l }, // 12
    Huffcodetab { xlen: 16, linmax: 0, table: &t13HB, hlen: &t13l }, // 13
    Huffcodetab { xlen: 0, linmax: 0, table: &[], hlen: &t16_5l }, // 14
    Huffcodetab { xlen: 16, linmax: 0, table: &t15HB, hlen: &t15l }, // 15
    Huffcodetab { xlen: 1, linmax: 1, table: &t16HB, hlen: &t16l }, // 16
    Huffcodetab { xlen: 2, linmax: 3, table: &t16HB, hlen: &t16l }, // 17
    Huffcodetab { xlen: 3, linmax: 7, table: &t16HB, hlen: &t16l }, // 18
    Huffcodetab { xlen: 4, linmax: 15, table: &t16HB, hlen: &t16l }, // 19
    Huffcodetab { xlen: 6, linmax: 63, table: &t16HB, hlen: &t16l }, // 20
    Huffcodetab { xlen: 8, linmax: 255, table: &t16HB, hlen: &t16l }, // 21
    Huffcodetab { xlen: 10, linmax: 1023, table: &t16HB, hlen: &t16l }, // 22
    Huffcodetab { xlen: 13, linmax: 8191, table: &t16HB, hlen: &t16l }, // 23
    Huffcodetab { xlen: 4, linmax: 15, table: &t24HB, hlen: &t24l }, // 24
    Huffcodetab { xlen: 5, linmax: 31, table: &t24HB, hlen: &t24l }, // 25
    Huffcodetab { xlen: 6, linmax: 63, table: &t24HB, hlen: &t24l }, // 26
    Huffcodetab { xlen: 7, linmax: 127, table: &t24HB, hlen: &t24l }, // 27
    Huffcodetab { xlen: 8, linmax: 255, table: &t24HB, hlen: &t24l }, // 28
    Huffcodetab { xlen: 9, linmax: 511, table: &t24HB, hlen: &t24l }, // 29
    Huffcodetab { xlen: 11, linmax: 2047, table: &t24HB, hlen: &t24l }, // 30
    Huffcodetab { xlen: 13, linmax: 8191, table: &t24HB, hlen: &t24l }, // 31
    Huffcodetab { xlen: 0, linmax: 0, table: &t32HB, hlen: &t32l }, // 32
    Huffcodetab { xlen: 0, linmax: 0, table: &t33HB, hlen: &t33l }, // 33
];

/// Port of `resolve_huffman_table()` (tables.h/tables.c): maps a
/// chosen table to the table whose codewords encode it.
///
/// Table 14 has no codewords of its own. The standard defines none,
/// and its `ht` entry has a code-length table but no codeword
/// table. The table search can still choose it, because it compares
/// candidates by their code lengths. So it must become a table that
/// can be written, before the side information or the codewords are
/// written. LAME writes table 16 in its place.
///
/// Every part of the code that uses a chosen table calls this
/// function. So no part of the bitstream writer depends on another
/// part converting the value first.
pub fn resolve_huffman_table(table_select: u32) -> u32 {
    if table_select == 14 {
        16
    } else {
        table_select
    }
}

/// Port of `largetbl` (tables.h/tables.c): packed code lengths,
/// `((ht[16].hlen[i]) << 16) + ht[24].hlen[i]` for `i` in 0..256.
#[rustfmt::skip]
pub const largetbl: [u32; 16 * 16] = [
    0x010004, 0x050005, 0x070007, 0x090008, 0x0a0009, 0x0a000a, 0x0b000a, 0x0b000b,
    0x0c000b, 0x0c000c, 0x0c000c, 0x0d000c, 0x0d000c, 0x0d000c, 0x0e000d, 0x0a000a,
    0x040005, 0x060006, 0x080007, 0x090008, 0x0a0009, 0x0b000a, 0x0b000a, 0x0b000b,
    0x0c000b, 0x0c000b, 0x0c000c, 0x0d000c, 0x0e000c, 0x0d000c, 0x0e000c, 0x0a000a,
    0x070007, 0x080007, 0x090008, 0x0a0009, 0x0b0009, 0x0b000a, 0x0c000a, 0x0c000b,
    0x0d000b, 0x0c000b, 0x0d000b, 0x0d000c, 0x0d000c, 0x0e000c, 0x0e000d, 0x0b0009,
    0x090008, 0x090008, 0x0a0009, 0x0b0009, 0x0b000a, 0x0c000a, 0x0c000a, 0x0c000b,
    0x0d000b, 0x0d000b, 0x0e000b, 0x0e000c, 0x0e000c, 0x0f000c, 0x0f000c, 0x0c0009,
    0x0a0009, 0x0a0009, 0x0b0009, 0x0b000a, 0x0c000a, 0x0c000a, 0x0d000a, 0x0d000b,
    0x0d000b, 0x0e000b, 0x0e000c, 0x0e000c, 0x0f000c, 0x0f000c, 0x0f000d, 0x0b0009,
    0x0a000a, 0x0a0009, 0x0b000a, 0x0b000a, 0x0c000a, 0x0d000a, 0x0d000b, 0x0e000b,
    0x0d000b, 0x0e000b, 0x0e000c, 0x0f000c, 0x0f000c, 0x0f000c, 0x10000c, 0x0c0009,
    0x0b000a, 0x0b000a, 0x0b000a, 0x0c000a, 0x0d000a, 0x0d000b, 0x0d000b, 0x0d000b,
    0x0e000b, 0x0e000c, 0x0e000c, 0x0e000c, 0x0f000c, 0x0f000c, 0x10000d, 0x0c0009,
    0x0b000b, 0x0b000a, 0x0c000a, 0x0c000a, 0x0d000b, 0x0d000b, 0x0d000b, 0x0e000b,
    0x0e000c, 0x0f000c, 0x0f000c, 0x0f000c, 0x0f000c, 0x11000d, 0x11000d, 0x0c000a,
    0x0b000b, 0x0c000b, 0x0c000b, 0x0d000b, 0x0d000b, 0x0d000b, 0x0e000b, 0x0e000b,
    0x0f000b, 0x0f000c, 0x0f000c, 0x0f000c, 0x10000c, 0x10000d, 0x10000d, 0x0c000a,
    0x0c000b, 0x0c000b, 0x0c000b, 0x0d000b, 0x0d000b, 0x0e000b, 0x0e000b, 0x0f000c,
    0x0f000c, 0x0f000c, 0x0f000c, 0x10000c, 0x0f000d, 0x10000d, 0x0f000d, 0x0d000a,
    0x0c000c, 0x0d000b, 0x0c000b, 0x0d000b, 0x0e000b, 0x0e000c, 0x0e000c, 0x0e000c,
    0x0f000c, 0x10000c, 0x10000c, 0x10000d, 0x11000d, 0x11000d, 0x10000d, 0x0c000a,
    0x0d000c, 0x0d000c, 0x0d000b, 0x0d000b, 0x0e000b, 0x0e000c, 0x0f000c, 0x10000c,
    0x10000c, 0x10000c, 0x10000c, 0x10000d, 0x10000d, 0x0f000d, 0x10000d, 0x0d000a,
    0x0d000c, 0x0e000c, 0x0e000c, 0x0e000c, 0x0e000c, 0x0f000c, 0x0f000c, 0x0f000c,
    0x0f000c, 0x11000c, 0x10000d, 0x10000d, 0x10000d, 0x10000d, 0x12000d, 0x0d000a,
    0x0f000c, 0x0e000c, 0x0e000c, 0x0e000c, 0x0f000c, 0x0f000c, 0x10000c, 0x10000c,
    0x10000d, 0x12000d, 0x11000d, 0x11000d, 0x11000d, 0x13000d, 0x11000d, 0x0d000a,
    0x0e000d, 0x0f000c, 0x0d000c, 0x0e000c, 0x10000c, 0x10000c, 0x0f000c, 0x10000d,
    0x10000d, 0x11000d, 0x12000d, 0x11000d, 0x13000d, 0x11000d, 0x10000d, 0x0d000a,
    0x0a0009, 0x0a0009, 0x0a0009, 0x0b0009, 0x0b0009, 0x0c0009, 0x0c0009, 0x0c0009,
    0x0d0009, 0x0d0009, 0x0d0009, 0x0d000a, 0x0d000a, 0x0d000a, 0x0d000a, 0x0a0006,
];

/// Port of `table23` (tables.h/tables.c): packed code lengths,
/// `((ht[2].hlen[i]) << 16) + ht[3].hlen[i]` for `i` in 0..9.
#[rustfmt::skip]
pub const table23: [u32; 3 * 3] = [
    0x010002, 0x040003, 0x070007,
    0x040004, 0x050004, 0x070007,
    0x060006, 0x070007, 0x080008,
];

/// Port of `table56` (tables.h/tables.c): packed code lengths,
/// `((ht[5].hlen[i]) << 16) + ht[6].hlen[i]` for `i` in 0..16.
#[rustfmt::skip]
pub const table56: [u32; 4 * 4] = [
    0x010003, 0x040004, 0x070006, 0x080008, 0x040004, 0x050004, 0x080006, 0x090007,
    0x070005, 0x080006, 0x090007, 0x0a0008, 0x080007, 0x080007, 0x090008, 0x0a0009,
];

/// Port of `MPEG_2` (tables.c `MPEG_t`): MPEG-2 LSF.
pub const MPEG_2: i32 = 0;
/// Port of `MPEG_1` (tables.c `MPEG_t`): MPEG-1.
pub const MPEG_1: i32 = 1;
/// Port of `MPEG_25` (tables.c `MPEG_t`): MPEG-2.5 LSF FhG
/// extension (1995-07-11 shn).
pub const MPEG_25: i32 = 2;

/// Port of `bitrate_table` (tables.h/tables.c): kbps by
/// [MPEG version][bitrate index]; 0 = free format, -1 = undefined.
#[rustfmt::skip]
pub const bitrate_table: [[i32; 16]; 3] = [
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, -1],
    [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, -1],
    [0, 8, 16, 24, 32, 40, 48, 56, 64, -1, -1, -1, -1, -1, -1, -1],
];

/// Port of `samplerate_table` (tables.h/tables.c): Hz by
/// [MPEG version][sampling-frequency index]; -1 = reserved.
#[rustfmt::skip]
pub const samplerate_table: [[i32; 4]; 3] = [
    [22050, 24000, 16000, -1],
    [44100, 48000, 32000, -1],
    [11025, 12000, 8000, -1],
];

/// Port of `full_bitrate_table` (tables.h/tables.c): the bitrates,
/// in kbps, that the bitrate-based tuning tables are indexed by: the
/// MPEG bitrates from 8 to 320 kbps, except the MPEG-2 rate of 144.
#[rustfmt::skip]
pub const full_bitrate_table: [i32; 17] = [
    8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];

/// Port of `lame_get_bitrate()` (tables.c, declared in lame.h): the
/// bitrate of a bitrate index in an MP3 frame header.
///
/// Reads the bitrate table of the standard. So a caller that reads
/// frame headers, of its own or of another encoder, can turn the
/// 4-bit field into kbps without its own copy of the table.
///
/// This is the index from the frame header, not a slot of the
/// statistics arrays. Index 0 is free format, and the 14 slots of
/// `lame_bitrate_hist()` are the indices 1 to 14. For the bitrates
/// of the current encode, use `lame_bitrate_kbps()`.
///
/// `mpeg_version`: 0 for MPEG-2, 1 for MPEG-1, 2 for MPEG-2.5.
/// `table_index`: a bitrate index, 0 to 15. Returns the bitrate in
/// kbps; 0 for free format; -1 for an index that the version does
/// not define, and for an argument outside these ranges.
pub fn lame_get_bitrate(mpeg_version: i32, table_index: i32) -> i32 {
    if (0..=2).contains(&mpeg_version) && (0..=15).contains(&table_index) {
        return bitrate_table[mpeg_version as usize][table_index as usize];
    }
    -1
}

/// Port of `lame_get_samplerate()` (tables.c, declared in lame.h):
/// the sample rate of a sampling-frequency index in an MP3 frame
/// header.
///
/// The same as [`lame_get_bitrate`], for the sample rate in the
/// frame header. It reads the sampling-frequency table of the
/// standard, so a caller that reads frame headers does not need its
/// own copy.
///
/// `mpeg_version`: 0 for MPEG-2, 1 for MPEG-1, 2 for MPEG-2.5.
/// `table_index`: a sampling-frequency index, 0 to 3. Returns the
/// sample rate in Hz; -1 for index 3, which the standard reserves,
/// and for an argument outside these ranges.
pub fn lame_get_samplerate(mpeg_version: i32, table_index: i32) -> i32 {
    if (0..=2).contains(&mpeg_version) && (0..=3).contains(&table_index) {
        return samplerate_table[mpeg_version as usize][table_index as usize];
    }
    -1
}

/// Port of `scfsi_band` (tables.h/tables.c): the scfsi_band table
/// from 2.4.2.7 of the IS.
#[rustfmt::skip]
pub const scfsi_band: [i32; 5] = [
    0, 6, 11, 16, 21,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ht_shape_and_unused_tables() {
        assert_eq!(ht.len(), HTN);
        // Tables 0 and 4 are unused: C NULL/NULL.
        for i in [0, 4] {
            assert_eq!(ht[i].xlen, 0);
            assert!(ht[i].table.is_empty());
            assert!(ht[i].hlen.is_empty());
        }
        // Table 14: code lengths but no codewords of its own.
        assert!(ht[14].table.is_empty());
        assert_eq!(ht[14].hlen.len(), 256);
        // Count1 tables 32/33.
        for i in [32, 33] {
            assert_eq!(ht[i].table.len(), 16);
            assert_eq!(ht[i].hlen.len(), 16);
        }
    }

    #[test]
    fn ht_xlen_linmax_spot_values() {
        assert_eq!((ht[1].xlen, ht[1].linmax), (2, 0));
        assert_eq!((ht[13].xlen, ht[13].linmax), (16, 0));
        assert_eq!((ht[16].xlen, ht[16].linmax), (1, 1));
        assert_eq!((ht[23].xlen, ht[23].linmax), (13, 8191));
        assert_eq!((ht[24].xlen, ht[24].linmax), (4, 15));
        assert_eq!((ht[31].xlen, ht[31].linmax), (13, 8191));
        // Tables 16..=31 share the 16x16 codeword/length tables.
        for entry in &ht[16..=31] {
            assert_eq!(entry.table.len(), 256);
            assert_eq!(entry.hlen.len(), 256);
        }
        // Small tables: table/hlen are xlen*xlen.
        for entry in ht[1..=13].iter().chain(&ht[15..=15]) {
            if entry.xlen > 0 {
                let n = (entry.xlen * entry.xlen) as usize;
                assert_eq!(entry.table.len(), n);
                assert_eq!(entry.hlen.len(), n);
            }
        }
    }

    #[test]
    fn codeword_spot_values() {
        assert_eq!(t1HB, [1, 1, 1, 0]);
        assert_eq!(t13HB[0], 1);
        assert_eq!(t16HB[0], 1);
        assert_eq!(t16HB[255], 3);
        assert_eq!(t24HB[0], 15);
        assert_eq!(t32HB[0], 1);
        assert_eq!(t32HB[15], 16);
        assert_eq!(t33HB[0], 15);
        assert_eq!(t33HB[15], 0);
        assert_eq!(t32l[0], 1);
        assert_eq!(t32l[15], 10);
        assert_eq!(t33l[0], 4);
        assert_eq!(t33l[15], 8);
    }

    #[test]
    fn packed_length_tables_match_ht() {
        // Invariants stated in the C comments above each table.
        for (i, &v) in largetbl.iter().enumerate() {
            assert_eq!(
                v,
                (u32::from(ht[16].hlen[i]) << 16) + u32::from(ht[24].hlen[i])
            );
        }
        for (i, &v) in table23.iter().enumerate() {
            assert_eq!(
                v,
                (u32::from(ht[2].hlen[i]) << 16) + u32::from(ht[3].hlen[i])
            );
        }
        for (i, &v) in table56.iter().enumerate() {
            assert_eq!(
                v,
                (u32::from(ht[5].hlen[i]) << 16) + u32::from(ht[6].hlen[i])
            );
        }
    }

    #[test]
    fn resolve_huffman_table_maps_only_14() {
        assert_eq!(resolve_huffman_table(14), 16);
        for t in [0, 1, 13, 15, 16, 31, 32, 33] {
            assert_eq!(resolve_huffman_table(t), t);
        }
    }

    #[test]
    fn bitrate_and_samplerate_tables() {
        assert_eq!(bitrate_table[MPEG_1 as usize][9], 128);
        assert_eq!(bitrate_table[MPEG_2 as usize][9], 80);
        assert_eq!(bitrate_table[MPEG_25 as usize][8], 64);
        assert_eq!(samplerate_table[MPEG_1 as usize], [44100, 48000, 32000, -1]);
        assert_eq!(samplerate_table[MPEG_2 as usize][0], 22050);
        assert_eq!(samplerate_table[MPEG_25 as usize][2], 8000);
        // MPEG-1 bitrates strictly increase over indices 1..=14.
        let row = &bitrate_table[MPEG_1 as usize];
        assert_eq!(row[0], 0);
        assert_eq!(row[15], -1);
        assert!(row[1..=14].windows(2).all(|w| w[0] < w[1]));
        // full_bitrate_table: 8..=320, strictly increasing, no 144.
        assert_eq!(full_bitrate_table.len(), 17);
        assert_eq!(full_bitrate_table[0], 8);
        assert_eq!(full_bitrate_table[16], 320);
        assert!(full_bitrate_table.windows(2).all(|w| w[0] < w[1]));
        assert!(!full_bitrate_table.contains(&144));
    }

    #[test]
    fn lame_get_bitrate_bounds() {
        assert_eq!(lame_get_bitrate(1, 9), 128);
        assert_eq!(lame_get_bitrate(0, 9), 80);
        assert_eq!(lame_get_bitrate(2, 8), 64);
        assert_eq!(lame_get_bitrate(1, 0), 0); // free format
        assert_eq!(lame_get_bitrate(1, 15), -1); // undefined index
        assert_eq!(lame_get_bitrate(2, 9), -1); // undefined for MPEG-2.5
        assert_eq!(lame_get_bitrate(-1, 9), -1);
        assert_eq!(lame_get_bitrate(3, 9), -1);
        assert_eq!(lame_get_bitrate(1, -1), -1);
        assert_eq!(lame_get_bitrate(1, 16), -1);
    }

    #[test]
    fn lame_get_samplerate_bounds() {
        assert_eq!(lame_get_samplerate(1, 0), 44100);
        assert_eq!(lame_get_samplerate(1, 1), 48000);
        assert_eq!(lame_get_samplerate(0, 0), 22050);
        assert_eq!(lame_get_samplerate(2, 2), 8000);
        assert_eq!(lame_get_samplerate(1, 3), -1); // reserved
        assert_eq!(lame_get_samplerate(-1, 0), -1);
        assert_eq!(lame_get_samplerate(3, 0), -1);
        assert_eq!(lame_get_samplerate(1, -1), -1);
        assert_eq!(lame_get_samplerate(1, 4), -1);
    }

    #[test]
    fn scfsi_band_values() {
        assert_eq!(scfsi_band, [0, 6, 11, 16, 21]);
        assert!(scfsi_band.windows(2).all(|w| w[0] < w[1]));
    }
}
