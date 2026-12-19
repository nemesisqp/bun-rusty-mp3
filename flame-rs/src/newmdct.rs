//! Port of `libmp3lame/newmdct.c` (with `newmdct.h`): the polyphase
//! analysis filterbank (`window_subband`) and the long/short MDCT
//! that turn PCM into the 576 spectral coefficients of one granule
//! (`mdct_sub48`).
//!
//! Skipped SIMD variants (scalar path only, per PORTING.md): the
//! ARM NEON `window_subband` (with its transposed `enw_t` table and
//! `init_enw_t`/`mdct_load_rev4` helpers), the 4-band-parallel NEON
//! `mdct_long_4`, and the NEON aliasing-reduction butterflies in
//! `mdct_sub48` (newmdct.c, `MDCT_NEON`). The scalar forms are the
//! reference the golden corpus was captured against on x86-64.
//!
//! Numeric fidelity: table values are transcribed digit for digit
//! from the C initializers. `enwindow` entries are constant
//! expressions the C compiler evaluates in `double` and rounds to
//! `FLOAT` on store; the `(expr) as FLOAT` form below does the
//! same. Likewise `SQRT2` (the double `M_SQRT2`) products and the
//! `double` literals in `mdct_short` are computed in `f64` and
//! rounded to [`FLOAT`] on assignment, exactly as C. Everything
//! else is `FLOAT` (f32) arithmetic in the C evaluation order; no
//! `mul_add` contraction is introduced.
//!
//! Original routines: Copyright (c) 1999-2000 Takehiro Tominaga.
//! FLAME modifications 2026-12-11/16 (NEON paths, skipped here).
//! LGPL-2.0-or-later, same as LAME/FLAME.

use crate::types::{
    sample_t, LameInternalFlags, FLOAT, NORM_TYPE, SBLIMIT, SHORT_TYPE, SQRT2, SUBBAND_LOOKBACK,
    SUBBAND_SAMPLES,
};

/// Port of `enwindow` (newmdct.c): the polyphase analysis window,
/// 285 coefficients. Each entry is the C constant expression
/// verbatim (evaluated in `f64`, rounded to [`FLOAT`]).
#[allow(
    non_upper_case_globals,
    clippy::approx_constant,
    clippy::excessive_precision
)]
static enwindow: [FLOAT; 285] = [
    (-4.77e-07 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (1.03951e-04 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (9.53674e-04 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (2.841473e-03 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (3.5758972e-02 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (3.401756e-03 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (9.83715e-04 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (9.9182e-05 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (1.2398e-05 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (1.91212e-04 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (2.283096e-03 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (1.6994476e-02 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (-1.8756866e-02 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (-2.630711e-03 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (-2.47478e-04 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (-1.4782e-05 * 0.740951125354959 / 2.384e-06) as FLOAT,
    (9.063471690191471e-01) as FLOAT,
    (1.960342806591213e-01) as FLOAT,
    (-4.77e-07 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (1.05858e-04 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (9.30786e-04 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (2.521515e-03 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (3.5694122e-02 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (3.643036e-03 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (9.91821e-04 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (9.6321e-05 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (1.1444e-05 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (1.65462e-04 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (2.110004e-03 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (1.6112804e-02 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (-1.9634247e-02 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (-2.803326e-03 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (-2.77042e-04 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (-1.6689e-05 * 0.773010453362737 / 2.384e-06) as FLOAT,
    (8.206787908286602e-01) as FLOAT,
    (3.901806440322567e-01) as FLOAT,
    (-4.77e-07 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (1.07288e-04 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (9.02653e-04 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (2.174854e-03 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (3.5586357e-02 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (3.858566e-03 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (9.95159e-04 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (9.3460e-05 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (1.0014e-05 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (1.40190e-04 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (1.937389e-03 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (1.5233517e-02 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (-2.0506859e-02 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (-2.974033e-03 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (-3.07560e-04 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (-1.8120e-05 * 0.803207531480645 / 2.384e-06) as FLOAT,
    (7.416505462720353e-01) as FLOAT,
    (5.805693545089249e-01) as FLOAT,
    (-4.77e-07 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (1.08242e-04 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (8.68797e-04 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (1.800537e-03 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (3.5435200e-02 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (4.049301e-03 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (9.94205e-04 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (9.0599e-05 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (9.060e-06 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (1.16348e-04 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (1.766682e-03 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (1.4358521e-02 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (-2.1372318e-02 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (-3.14188e-03 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (-3.39031e-04 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (-1.9550e-05 * 0.831469612302545 / 2.384e-06) as FLOAT,
    (6.681786379192989e-01) as FLOAT,
    (7.653668647301797e-01) as FLOAT,
    (-4.77e-07 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (1.08719e-04 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (8.29220e-04 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (1.399517e-03 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (3.5242081e-02 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (4.215240e-03 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (9.89437e-04 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (8.7261e-05 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (8.106e-06 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (9.3937e-05 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (1.597881e-03 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (1.3489246e-02 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (-2.2228718e-02 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (-3.306866e-03 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (-3.71456e-04 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (-2.1458e-05 * 0.857728610000272 / 2.384e-06) as FLOAT,
    (5.993769336819237e-01) as FLOAT,
    (9.427934736519954e-01) as FLOAT,
    (-4.77e-07 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (1.08719e-04 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (7.8392e-04 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (9.71317e-04 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (3.5007000e-02 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (4.357815e-03 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (9.80854e-04 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (8.3923e-05 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (7.629e-06 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (7.2956e-05 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (1.432419e-03 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (1.2627602e-02 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (-2.3074150e-02 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (-3.467083e-03 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (-4.04358e-04 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (-2.3365e-05 * 0.881921264348355 / 2.384e-06) as FLOAT,
    (5.345111359507916e-01) as FLOAT,
    (1.111140466039205e+00) as FLOAT,
    (-9.54e-07 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (1.08242e-04 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (7.31945e-04 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (5.15938e-04 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (3.4730434e-02 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (4.477024e-03 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (9.68933e-04 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (8.0585e-05 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (6.676e-06 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (5.2929e-05 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (1.269817e-03 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (1.1775017e-02 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (-2.3907185e-02 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (-3.622532e-03 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (-4.38213e-04 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (-2.5272e-05 * 0.903989293123443 / 2.384e-06) as FLOAT,
    (4.729647758913199e-01) as FLOAT,
    (1.268786568327291e+00) as FLOAT,
    (-9.54e-07 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (1.06812e-04 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (6.74248e-04 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (3.3379e-05 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (3.4412861e-02 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (4.573822e-03 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (9.54151e-04 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (7.6771e-05 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (6.199e-06 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (3.4332e-05 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (1.111031e-03 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (1.0933399e-02 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (-2.4725437e-02 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (-3.771782e-03 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (-4.72546e-04 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (-2.7657e-05 * 0.92387953251128675613 / 2.384e-06) as FLOAT,
    (4.1421356237309504879e-01) as FLOAT,
    (1.414213562373095e+00) as FLOAT,
    (-9.54e-07 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (1.05381e-04 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (6.10352e-04 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (-4.75883e-04 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (3.4055710e-02 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (4.649162e-03 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (9.35555e-04 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (7.3433e-05 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (5.245e-06 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (1.7166e-05 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (9.56535e-04 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (1.0103703e-02 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (-2.5527000e-02 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (-3.914356e-03 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (-5.07355e-04 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (-3.0041e-05 * 0.941544065183021 / 2.384e-06) as FLOAT,
    (3.578057213145241e-01) as FLOAT,
    (1.546020906725474e+00) as FLOAT,
    (-9.54e-07 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (1.02520e-04 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (5.39303e-04 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (-1.011848e-03 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (3.3659935e-02 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (4.703045e-03 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (9.15051e-04 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (7.0095e-05 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (4.768e-06 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (9.54e-07 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (8.06808e-04 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (9.287834e-03 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (-2.6310921e-02 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (-4.048824e-03 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (-5.42164e-04 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (-3.2425e-05 * 0.956940335732209 / 2.384e-06) as FLOAT,
    (3.033466836073424e-01) as FLOAT,
    (1.662939224605090e+00) as FLOAT,
    (-1.431e-06 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (9.9182e-05 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (4.62532e-04 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (-1.573563e-03 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (3.3225536e-02 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (4.737377e-03 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (8.91685e-04 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (6.6280e-05 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (4.292e-06 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (-1.3828e-05 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (6.61850e-04 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (8.487225e-03 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (-2.7073860e-02 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (-4.174709e-03 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (-5.76973e-04 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (-3.4809e-05 * 0.970031253194544 / 2.384e-06) as FLOAT,
    (2.504869601913055e-01) as FLOAT,
    (1.763842528696710e+00) as FLOAT,
    (-1.431e-06 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (9.5367e-05 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (3.78609e-04 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (-2.161503e-03 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (3.2754898e-02 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (4.752159e-03 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (8.66413e-04 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (6.2943e-05 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (3.815e-06 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (-2.718e-05 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (5.22137e-04 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (7.703304e-03 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (-2.7815342e-02 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (-4.290581e-03 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (-6.11782e-04 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (-3.7670e-05 * 0.98078528040323 / 2.384e-06) as FLOAT,
    (1.989123673796580e-01) as FLOAT,
    (1.847759065022573e+00) as FLOAT,
    (-1.907e-06 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (9.0122e-05 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (2.88486e-04 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (-2.774239e-03 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (3.2248020e-02 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (4.748821e-03 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (8.38757e-04 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (5.9605e-05 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (3.338e-06 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (-3.9577e-05 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (3.88145e-04 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (6.937027e-03 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (-2.8532982e-02 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (-4.395962e-03 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (-6.46591e-04 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (-4.0531e-05 * 0.989176509964781 / 2.384e-06) as FLOAT,
    (1.483359875383474e-01) as FLOAT,
    (1.913880671464418e+00) as FLOAT,
    (-1.907e-06 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (8.4400e-05 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (1.91689e-04 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (-3.411293e-03 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (3.1706810e-02 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (4.728317e-03 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (8.09669e-04 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (5.579e-05 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (3.338e-06 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (-5.0545e-05 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (2.59876e-04 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (6.189346e-03 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (-2.9224873e-02 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (-4.489899e-03 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (-6.80923e-04 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (-4.3392e-05 * 0.995184726672197 / 2.384e-06) as FLOAT,
    (9.849140335716425e-02) as FLOAT,
    (1.961570560806461e+00) as FLOAT,
    (-2.384e-06 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (7.7724e-05 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (8.8215e-05 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (-4.072189e-03 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (3.1132698e-02 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (4.691124e-03 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (7.79152e-04 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (5.2929e-05 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (2.861e-06 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (-6.0558e-05 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (1.37329e-04 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (5.462170e-03 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (-2.9890060e-02 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (-4.570484e-03 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (-7.14302e-04 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (-4.6253e-05 * 0.998795456205172 / 2.384e-06) as FLOAT,
    (4.912684976946725e-02) as FLOAT,
    (1.990369453344394e+00) as FLOAT,
    (3.5780907e-02 * SQRT2 * 0.5 / 2.384e-06) as FLOAT,
    (1.7876148e-02 * SQRT2 * 0.5 / 2.384e-06) as FLOAT,
    (3.134727e-03 * SQRT2 * 0.5 / 2.384e-06) as FLOAT,
    (2.457142e-03 * SQRT2 * 0.5 / 2.384e-06) as FLOAT,
    (9.71317e-04 * SQRT2 * 0.5 / 2.384e-06) as FLOAT,
    (2.18868e-04 * SQRT2 * 0.5 / 2.384e-06) as FLOAT,
    (1.01566e-04 * SQRT2 * 0.5 / 2.384e-06) as FLOAT,
    (1.3828e-05 * SQRT2 * 0.5 / 2.384e-06) as FLOAT,
    (3.0526638e-02 / 2.384e-06) as FLOAT,
    (4.638195e-03 / 2.384e-06) as FLOAT,
    (7.47204e-04 / 2.384e-06) as FLOAT,
    (4.9591e-05 / 2.384e-06) as FLOAT,
    (4.756451e-03 / 2.384e-06) as FLOAT,
    (2.1458e-05 / 2.384e-06) as FLOAT,
    (-6.9618e-05 / 2.384e-06) as FLOAT,
];

/// Port of `NS` (newmdct.c): short-block MDCT length.
const NS: usize = 12;
/// Port of `NL` (newmdct.c): long-block window length.
const NL: usize = 36;

/// Port of `win` (newmdct.c): the four MDCT windows
/// (`NORM_TYPE`/`START_TYPE`/`SHORT_TYPE`/`STOP_TYPE`), with the
/// long-block tangent/cosine/alias tables packed into the
/// `SHORT_TYPE` row after its three window values (see the
/// `*_OFFSET` constants). Values transcribed digit for digit; the
/// near-zero entries are the C table's own (the window is folded
/// into `tantab_l`, leaving only rounding residue).
#[allow(non_upper_case_globals, clippy::excessive_precision)]
static win: [[FLOAT; NL]; 4] = [
    [
        2.382191739347913e-13,
        6.423305872147834e-13,
        9.400849094049688e-13,
        1.122435026096556e-12,
        1.183840321267481e-12,
        1.122435026096556e-12,
        9.400849094049690e-13,
        6.423305872147839e-13,
        2.382191739347918e-13,
        5.456116108943412e-12,
        4.878985199565852e-12,
        4.240448995017367e-12,
        3.559909094758252e-12,
        2.858043359288075e-12,
        2.156177623817898e-12,
        1.475637723558783e-12,
        8.371015190102974e-13,
        2.599706096327376e-13,
        -5.456116108943412e-12,
        -4.878985199565852e-12,
        -4.240448995017367e-12,
        -3.559909094758252e-12,
        -2.858043359288076e-12,
        -2.156177623817898e-12,
        -1.475637723558783e-12,
        -8.371015190102975e-13,
        -2.599706096327376e-13,
        -2.382191739347923e-13,
        -6.423305872147843e-13,
        -9.400849094049696e-13,
        -1.122435026096556e-12,
        -1.183840321267481e-12,
        -1.122435026096556e-12,
        -9.400849094049694e-13,
        -6.423305872147840e-13,
        -2.382191739347918e-13,
    ],
    [
        2.382191739347913e-13,
        6.423305872147834e-13,
        9.400849094049688e-13,
        1.122435026096556e-12,
        1.183840321267481e-12,
        1.122435026096556e-12,
        9.400849094049688e-13,
        6.423305872147841e-13,
        2.382191739347918e-13,
        5.456116108943413e-12,
        4.878985199565852e-12,
        4.240448995017367e-12,
        3.559909094758253e-12,
        2.858043359288075e-12,
        2.156177623817898e-12,
        1.475637723558782e-12,
        8.371015190102975e-13,
        2.599706096327376e-13,
        -5.461314069809755e-12,
        -4.921085770524055e-12,
        -4.343405037091838e-12,
        -3.732668368707687e-12,
        -3.093523840190885e-12,
        -2.430835727329465e-12,
        -1.734679010007751e-12,
        -9.748253656609281e-13,
        -2.797435120168326e-13,
        0.000000000000000e+00,
        0.000000000000000e+00,
        0.000000000000000e+00,
        0.000000000000000e+00,
        0.000000000000000e+00,
        0.000000000000000e+00,
        -2.283748241799531e-13,
        -4.037858874020686e-13,
        -2.146547464825323e-13,
    ],
    [
        1.316524975873958e-01, /* win[SHORT_TYPE] */
        4.142135623730950e-01,
        7.673269879789602e-01,
        1.091308501069271e+00, /* tantab_l */
        1.303225372841206e+00,
        1.569685577117490e+00,
        1.920982126971166e+00,
        2.414213562373094e+00,
        3.171594802363212e+00,
        4.510708503662055e+00,
        7.595754112725146e+00,
        2.290376554843115e+01,
        0.98480775301220802032, /* cx */
        0.64278760968653936292,
        0.34202014332566882393,
        0.93969262078590842791,
        -0.17364817766693030343,
        -0.76604444311897790243,
        0.86602540378443870761,
        0.500000000000000e+00,
        -5.144957554275265e-01, /* ca */
        -4.717319685649723e-01,
        -3.133774542039019e-01,
        -1.819131996109812e-01,
        -9.457419252642064e-02,
        -4.096558288530405e-02,
        -1.419856857247115e-02,
        -3.699974673760037e-03,
        8.574929257125442e-01, /* cs */
        8.817419973177052e-01,
        9.496286491027329e-01,
        9.833145924917901e-01,
        9.955178160675857e-01,
        9.991605581781475e-01,
        9.998991952444470e-01,
        9.999931550702802e-01,
    ],
    [
        0.000000000000000e+00,
        0.000000000000000e+00,
        0.000000000000000e+00,
        0.000000000000000e+00,
        0.000000000000000e+00,
        0.000000000000000e+00,
        2.283748241799531e-13,
        4.037858874020686e-13,
        2.146547464825323e-13,
        5.461314069809755e-12,
        4.921085770524055e-12,
        4.343405037091838e-12,
        3.732668368707687e-12,
        3.093523840190885e-12,
        2.430835727329466e-12,
        1.734679010007751e-12,
        9.748253656609281e-13,
        2.797435120168326e-13,
        -5.456116108943413e-12,
        -4.878985199565852e-12,
        -4.240448995017367e-12,
        -3.559909094758253e-12,
        -2.858043359288075e-12,
        -2.156177623817898e-12,
        -1.475637723558782e-12,
        -8.371015190102975e-13,
        -2.599706096327376e-13,
        -2.382191739347913e-13,
        -6.423305872147834e-13,
        -9.400849094049688e-13,
        -1.122435026096556e-12,
        -1.183840321267481e-12,
        -1.122435026096556e-12,
        -9.400849094049688e-13,
        -6.423305872147841e-13,
        -2.382191739347918e-13,
    ],
];

/// Port of `TANTAB_L_OFFSET` (newmdct.c): the tangents of the long
/// window, 9 values, inside `win[SHORT_TYPE]`.
const TANTAB_L_OFFSET: usize = 3;
/// Port of `CX_OFFSET` (newmdct.c): the cosines of `mdct_long`,
/// 8 values, inside `win[SHORT_TYPE]`.
const CX_OFFSET: usize = 12;
/// Port of `CA_OFFSET` (newmdct.c): the alias reduction butterfly,
/// 8 values, inside `win[SHORT_TYPE]`.
const CA_OFFSET: usize = 20;
/// Port of `CS_OFFSET` (newmdct.c): the alias reduction butterfly,
/// 8 values, inside `win[SHORT_TYPE]`.
const CS_OFFSET: usize = 28;

/// Port of `order` (newmdct.c): subband order of the new IDCT
/// routine (Takehiro Tominaga). C `int[32]`; `usize` here because
/// every use is an index.
#[allow(non_upper_case_globals)]
static order: [usize; SBLIMIT] = [
    0, 1, 16, 17, 8, 9, 24, 25, 4, 5, 20, 21, 12, 13, 28, 29, 2, 3, 18, 19, 10, 11, 26, 27, 6, 7,
    22, 23, 14, 15, 30, 31,
];

/// Port of `window_subband()` (newmdct.c), scalar path: one step of
/// the polyphase analysis filterbank, returning the 32 subband
/// samples in `a` (C `FLOAT a[SBLIMIT]`).
///
/// The C pointer `x1` becomes the index `x1` into `x`; the routine
/// reads `x[x1 - 286 ..= x1 + 224]` (the lookback history plus the
/// new samples), so the caller must provide that span, exactly as
/// the C caller provides the buffer around its pointer.
#[allow(clippy::explicit_counter_loop)] // C increments x1/x2/wp beside i
fn window_subband(x: &[sample_t], x1: usize, a: &mut [FLOAT]) {
    let mut wp: i32 = 10; // C: enwindow + 10
    let mut x1 = x1 as i32;
    let mut x2 = x1 + (238 - 14 - 286); // C: &x1[238 - 14 - 286]
    for i in -15i32..0 {
        let mut w = enwindow[(wp - 10) as usize];
        let mut s = x[(x2 - 224) as usize] * w;
        let mut t = x[(x1 + 224) as usize] * w;
        w = enwindow[(wp - 9) as usize];
        s += x[(x2 - 160) as usize] * w;
        t += x[(x1 + 160) as usize] * w;
        w = enwindow[(wp - 8) as usize];
        s += x[(x2 - 96) as usize] * w;
        t += x[(x1 + 96) as usize] * w;
        w = enwindow[(wp - 7) as usize];
        s += x[(x2 - 32) as usize] * w;
        t += x[(x1 + 32) as usize] * w;
        w = enwindow[(wp - 6) as usize];
        s += x[(x2 + 32) as usize] * w;
        t += x[(x1 - 32) as usize] * w;
        w = enwindow[(wp - 5) as usize];
        s += x[(x2 + 96) as usize] * w;
        t += x[(x1 - 96) as usize] * w;
        w = enwindow[(wp - 4) as usize];
        s += x[(x2 + 160) as usize] * w;
        t += x[(x1 - 160) as usize] * w;
        w = enwindow[(wp - 3) as usize];
        s += x[(x2 + 224) as usize] * w;
        t += x[(x1 - 224) as usize] * w;

        w = enwindow[(wp - 2) as usize];
        s += x[(x1 - 256) as usize] * w;
        t -= x[(x2 + 256) as usize] * w;
        w = enwindow[(wp - 1) as usize];
        s += x[(x1 - 192) as usize] * w;
        t -= x[(x2 + 192) as usize] * w;
        w = enwindow[wp as usize];
        s += x[(x1 - 128) as usize] * w;
        t -= x[(x2 + 128) as usize] * w;
        w = enwindow[(wp + 1) as usize];
        s += x[(x1 - 64) as usize] * w;
        t -= x[(x2 + 64) as usize] * w;
        w = enwindow[(wp + 2) as usize];
        s += x[x1 as usize] * w;
        t -= x[x2 as usize] * w;
        w = enwindow[(wp + 3) as usize];
        s += x[(x1 + 64) as usize] * w;
        t -= x[(x2 - 64) as usize] * w;
        w = enwindow[(wp + 4) as usize];
        s += x[(x1 + 128) as usize] * w;
        t -= x[(x2 - 128) as usize] * w;
        w = enwindow[(wp + 5) as usize];
        s += x[(x1 + 192) as usize] * w;
        t -= x[(x2 - 192) as usize] * w;

        /*
         * this multiplyer could be removed, but it needs more 256 FLOAT data.
         * thinking about the data cache performance, I think we should not
         * use such a huge table. tt 2000/Oct/25
         */
        s *= enwindow[(wp + 6) as usize];
        w = t - s;
        a[(30 + i * 2) as usize] = t + s;
        a[(31 + i * 2) as usize] = enwindow[(wp + 7) as usize] * w;
        wp += 18;
        x1 -= 1;
        x2 += 1;
    }
    {
        let mut t = x[(x1 - 16) as usize] * enwindow[(wp - 10) as usize];
        let mut s = x[(x1 - 32) as usize] * enwindow[(wp - 2) as usize];
        t += (x[(x1 - 48) as usize] - x[(x1 + 16) as usize]) * enwindow[(wp - 9) as usize];
        s += x[(x1 - 96) as usize] * enwindow[(wp - 1) as usize];
        t += (x[(x1 - 80) as usize] + x[(x1 + 48) as usize]) * enwindow[(wp - 8) as usize];
        s += x[(x1 - 160) as usize] * enwindow[wp as usize];
        t += (x[(x1 - 112) as usize] - x[(x1 + 80) as usize]) * enwindow[(wp - 7) as usize];
        s += x[(x1 - 224) as usize] * enwindow[(wp + 1) as usize];
        t += (x[(x1 - 144) as usize] + x[(x1 + 112) as usize]) * enwindow[(wp - 6) as usize];
        s -= x[(x1 + 32) as usize] * enwindow[(wp + 2) as usize];
        t += (x[(x1 - 176) as usize] - x[(x1 + 144) as usize]) * enwindow[(wp - 5) as usize];
        s -= x[(x1 + 96) as usize] * enwindow[(wp + 3) as usize];
        t += (x[(x1 - 208) as usize] + x[(x1 + 176) as usize]) * enwindow[(wp - 4) as usize];
        s -= x[(x1 + 160) as usize] * enwindow[(wp + 4) as usize];
        t += (x[(x1 - 240) as usize] - x[(x1 + 208) as usize]) * enwindow[(wp - 3) as usize];
        s -= x[(x1 + 224) as usize];

        let u = s - t;
        let v = s + t;

        t = a[14];
        s = a[15] - t;

        a[31] = v + t; /* A0 */
        a[30] = u + s; /* A1 */
        a[15] = u - s; /* A2 */
        a[14] = v - t; /* A3 */
    }
    {
        let mut xr = a[28] - a[0];
        a[0] += a[28];
        a[28] = xr * enwindow[(wp + (-2 * 18 + 7)) as usize];
        xr = a[29] - a[1];
        a[1] += a[29];
        a[29] = xr * enwindow[(wp + (-2 * 18 + 7)) as usize];

        xr = a[26] - a[2];
        a[2] += a[26];
        a[26] = xr * enwindow[(wp + (-4 * 18 + 7)) as usize];
        xr = a[27] - a[3];
        a[3] += a[27];
        a[27] = xr * enwindow[(wp + (-4 * 18 + 7)) as usize];

        xr = a[24] - a[4];
        a[4] += a[24];
        a[24] = xr * enwindow[(wp + (-6 * 18 + 7)) as usize];
        xr = a[25] - a[5];
        a[5] += a[25];
        a[25] = xr * enwindow[(wp + (-6 * 18 + 7)) as usize];

        xr = a[22] - a[6];
        a[6] += a[22];
        a[22] = (xr as f64 * SQRT2) as FLOAT;
        xr = a[23] - a[7];
        a[7] += a[23];
        a[23] = ((xr as f64 * SQRT2) - a[7] as f64) as FLOAT;
        a[7] -= a[6];
        a[22] -= a[7];
        a[23] -= a[22];

        xr = a[6];
        a[6] = a[31] - xr;
        a[31] += xr;
        xr = a[7];
        a[7] = a[30] - xr;
        a[30] += xr;
        xr = a[22];
        a[22] = a[15] - xr;
        a[15] += xr;
        xr = a[23];
        a[23] = a[14] - xr;
        a[14] += xr;

        xr = a[20] - a[8];
        a[8] += a[20];
        a[20] = xr * enwindow[(wp + (-10 * 18 + 7)) as usize];
        xr = a[21] - a[9];
        a[9] += a[21];
        a[21] = xr * enwindow[(wp + (-10 * 18 + 7)) as usize];

        xr = a[18] - a[10];
        a[10] += a[18];
        a[18] = xr * enwindow[(wp + (-12 * 18 + 7)) as usize];
        xr = a[19] - a[11];
        a[11] += a[19];
        a[19] = xr * enwindow[(wp + (-12 * 18 + 7)) as usize];

        xr = a[16] - a[12];
        a[12] += a[16];
        a[16] = xr * enwindow[(wp + (-14 * 18 + 7)) as usize];
        xr = a[17] - a[13];
        a[13] += a[17];
        a[17] = xr * enwindow[(wp + (-14 * 18 + 7)) as usize];

        xr = -a[20] + a[24];
        a[20] += a[24];
        a[24] = xr * enwindow[(wp + (-12 * 18 + 7)) as usize];
        xr = -a[21] + a[25];
        a[21] += a[25];
        a[25] = xr * enwindow[(wp + (-12 * 18 + 7)) as usize];

        xr = a[4] - a[8];
        a[4] += a[8];
        a[8] = xr * enwindow[(wp + (-12 * 18 + 7)) as usize];
        xr = a[5] - a[9];
        a[5] += a[9];
        a[9] = xr * enwindow[(wp + (-12 * 18 + 7)) as usize];

        xr = a[0] - a[12];
        a[0] += a[12];
        a[12] = xr * enwindow[(wp + (-4 * 18 + 7)) as usize];
        xr = a[1] - a[13];
        a[1] += a[13];
        a[13] = xr * enwindow[(wp + (-4 * 18 + 7)) as usize];
        xr = a[16] - a[28];
        a[16] += a[28];
        a[28] = xr * enwindow[(wp + (-4 * 18 + 7)) as usize];
        xr = -a[17] + a[29];
        a[17] += a[29];
        a[29] = xr * enwindow[(wp + (-4 * 18 + 7)) as usize];

        xr = (SQRT2 * ((a[2] - a[10]) as f64)) as FLOAT;
        a[2] += a[10];
        a[10] = xr;
        xr = (SQRT2 * ((a[3] - a[11]) as f64)) as FLOAT;
        a[3] += a[11];
        a[11] = xr;
        xr = (SQRT2 * ((-a[18] + a[26]) as f64)) as FLOAT;
        a[18] += a[26];
        a[26] = xr - a[18];
        xr = (SQRT2 * ((-a[19] + a[27]) as f64)) as FLOAT;
        a[19] += a[27];
        a[27] = xr - a[19];

        xr = a[2];
        a[19] -= a[3];
        a[3] -= xr;
        a[2] = a[31] - xr;
        a[31] += xr;
        xr = a[3];
        a[11] -= a[19];
        a[18] -= xr;
        a[3] = a[30] - xr;
        a[30] += xr;
        xr = a[18];
        a[27] -= a[11];
        a[19] -= xr;
        a[18] = a[15] - xr;
        a[15] += xr;

        xr = a[19];
        a[10] -= xr;
        a[19] = a[14] - xr;
        a[14] += xr;
        xr = a[10];
        a[11] -= xr;
        a[10] = a[23] - xr;
        a[23] += xr;
        xr = a[11];
        a[26] -= xr;
        a[11] = a[22] - xr;
        a[22] += xr;
        xr = a[26];
        a[27] -= xr;
        a[26] = a[7] - xr;
        a[7] += xr;

        xr = a[27];
        a[27] = a[6] - xr;
        a[6] += xr;

        xr = (SQRT2 * ((a[0] - a[4]) as f64)) as FLOAT;
        a[0] += a[4];
        a[4] = xr;
        xr = (SQRT2 * ((a[1] - a[5]) as f64)) as FLOAT;
        a[1] += a[5];
        a[5] = xr;
        xr = (SQRT2 * ((a[16] - a[20]) as f64)) as FLOAT;
        a[16] += a[20];
        a[20] = xr;
        xr = (SQRT2 * ((a[17] - a[21]) as f64)) as FLOAT;
        a[17] += a[21];
        a[21] = xr;

        xr = (-SQRT2 * ((a[8] - a[12]) as f64)) as FLOAT;
        a[8] += a[12];
        a[12] = xr - a[8];
        xr = (-SQRT2 * ((a[9] - a[13]) as f64)) as FLOAT;
        a[9] += a[13];
        a[13] = xr - a[9];
        xr = (-SQRT2 * ((a[25] - a[29]) as f64)) as FLOAT;
        a[25] += a[29];
        a[29] = xr - a[25];
        xr = (-SQRT2 * ((a[24] + a[28]) as f64)) as FLOAT;
        a[24] -= a[28];
        a[28] = xr - a[24];

        xr = a[24] - a[16];
        a[24] = xr;
        xr = a[20] - xr;
        a[20] = xr;
        xr = a[28] - xr;
        a[28] = xr;

        xr = a[25] - a[17];
        a[25] = xr;
        xr = a[21] - xr;
        a[21] = xr;
        xr = a[29] - xr;
        a[29] = xr;

        xr = a[17] - a[1];
        a[17] = xr;
        xr = a[9] - xr;
        a[9] = xr;
        xr = a[25] - xr;
        a[25] = xr;
        xr = a[5] - xr;
        a[5] = xr;
        xr = a[21] - xr;
        a[21] = xr;
        xr = a[13] - xr;
        a[13] = xr;
        xr = a[29] - xr;
        a[29] = xr;

        xr = a[1] - a[0];
        a[1] = xr;
        xr = a[16] - xr;
        a[16] = xr;
        xr = a[17] - xr;
        a[17] = xr;
        xr = a[8] - xr;
        a[8] = xr;
        xr = a[9] - xr;
        a[9] = xr;
        xr = a[24] - xr;
        a[24] = xr;
        xr = a[25] - xr;
        a[25] = xr;
        xr = a[4] - xr;
        a[4] = xr;
        xr = a[5] - xr;
        a[5] = xr;
        xr = a[20] - xr;
        a[20] = xr;
        xr = a[21] - xr;
        a[21] = xr;
        xr = a[12] - xr;
        a[12] = xr;
        xr = a[13] - xr;
        a[13] = xr;
        xr = a[28] - xr;
        a[28] = xr;
        xr = a[29] - xr;
        a[29] = xr;

        xr = a[0];
        a[0] += a[31];
        a[31] -= xr;
        xr = a[1];
        a[1] += a[30];
        a[30] -= xr;
        xr = a[16];
        a[16] += a[15];
        a[15] -= xr;
        xr = a[17];
        a[17] += a[14];
        a[14] -= xr;
        xr = a[8];
        a[8] += a[23];
        a[23] -= xr;
        xr = a[9];
        a[9] += a[22];
        a[22] -= xr;
        xr = a[24];
        a[24] += a[7];
        a[7] -= xr;
        xr = a[25];
        a[25] += a[6];
        a[6] -= xr;
        xr = a[4];
        a[4] += a[27];
        a[27] -= xr;
        xr = a[5];
        a[5] += a[26];
        a[26] -= xr;
        xr = a[20];
        a[20] += a[11];
        a[11] -= xr;
        xr = a[21];
        a[21] += a[10];
        a[10] -= xr;
        xr = a[12];
        a[12] += a[19];
        a[19] -= xr;
        xr = a[13];
        a[13] += a[18];
        a[18] -= xr;
        xr = a[28];
        a[28] += a[3];
        a[3] -= xr;
        xr = a[29];
        a[29] += a[2];
        a[2] -= xr;
    }
}

/// Port of `mdct_short()` (newmdct.c): three 12-point short-block
/// MDCTs in place on the 18 values of `inout`, results stored side
/// by side (C comment in newmdct.c). The `1e-11` scale factors
/// cancel the huge window/tangent values folded into the input by
/// `mdct_sub48`; they are `double` literals in C, so the products
/// are `f64` rounded to [`FLOAT`] on assignment.
#[allow(clippy::erasing_op, clippy::identity_op, clippy::excessive_precision)] // C index forms kept: 3 * 0, 0 * 3
fn mdct_short(inout: &mut [FLOAT]) {
    for l in 0..3 {
        let base = l;

        let mut ts0 = inout[base + 2 * 3] * win[SHORT_TYPE as usize][0] - inout[base + 5 * 3];
        let mut tc0 = inout[base + 0 * 3] * win[SHORT_TYPE as usize][2] - inout[base + 3 * 3];
        let mut tc1 = ts0 + tc0;
        let mut tc2 = ts0 - tc0;

        ts0 = inout[base + 5 * 3] * win[SHORT_TYPE as usize][0] + inout[base + 2 * 3];
        tc0 = inout[base + 3 * 3] * win[SHORT_TYPE as usize][2] + inout[base + 0 * 3];
        let mut ts1 = ts0 + tc0;
        let mut ts2 = -ts0 + tc0;

        tc0 = ((inout[base + 1 * 3] * win[SHORT_TYPE as usize][1] - inout[base + 4 * 3]) as f64
            * 2.069978111953089e-11) as FLOAT; /* tritab_s[1] */
        ts0 = ((inout[base + 4 * 3] * win[SHORT_TYPE as usize][1] + inout[base + 1 * 3]) as f64
            * 2.069978111953089e-11) as FLOAT; /* tritab_s[1] */

        inout[base + 3 * 0] = ((tc1 as f64 * 1.907525191737280e-11) + tc0 as f64) as FLOAT; /* tritab_s[2] */
        inout[base + 3 * 5] = ((-ts1 as f64 * 1.907525191737280e-11) + ts0 as f64) as FLOAT; /* tritab_s[0] */

        tc2 = ((tc2 as f64 * 0.86602540378443870761) * 1.907525191737281e-11) as FLOAT; /* tritab_s[2] */
        ts1 = (((ts1 as f64 * 0.5) * 1.907525191737281e-11) + ts0 as f64) as FLOAT;
        inout[base + 3 * 1] = tc2 - ts1;
        inout[base + 3 * 2] = tc2 + ts1;

        tc1 = (((tc1 as f64 * 0.5) * 1.907525191737281e-11) - tc0 as f64) as FLOAT;
        ts2 = ((ts2 as f64 * 0.86602540378443870761) * 1.907525191737281e-11) as FLOAT; /* tritab_s[0] */
        inout[base + 3 * 3] = tc1 + ts2;
        inout[base + 3 * 4] = tc1 - ts2;
    }
}

/// Port of `mdct_long()` (newmdct.c): the 18-point long-block MDCT,
/// `in_` (C `in`) to `out`, both [`SUBBAND_SAMPLES`] long.
fn mdct_long(out: &mut [FLOAT], in_: &[FLOAT]) {
    let cx = &win[SHORT_TYPE as usize][CX_OFFSET..CX_OFFSET + 8];
    let mut ct: FLOAT;
    let mut st: FLOAT;
    {
        /* 1,2, 5,6, 9,10, 13,14, 17 */
        let tc1 = in_[17] - in_[9];
        let tc3 = in_[15] - in_[11];
        let tc4 = in_[14] - in_[12];
        let ts5 = in_[0] + in_[8];
        let mut ts6 = in_[1] + in_[7];
        let ts7 = in_[2] + in_[6];
        let ts8 = in_[3] + in_[5];

        out[17] = (ts5 + ts7 - ts8) - (ts6 - in_[4]);
        st = (ts5 + ts7 - ts8) * cx[7] + (ts6 - in_[4]);
        ct = (tc1 - tc3 - tc4) * cx[6];
        out[5] = ct + st;
        out[6] = ct - st;

        let tc2 = (in_[16] - in_[10]) * cx[6];
        ts6 = ts6 * cx[7] + in_[4];
        ct = tc1 * cx[0] + tc2 + tc3 * cx[1] + tc4 * cx[2];
        st = -ts5 * cx[4] + ts6 - ts7 * cx[5] + ts8 * cx[3];
        out[1] = ct + st;
        out[2] = ct - st;

        ct = tc1 * cx[1] - tc2 - tc3 * cx[2] + tc4 * cx[0];
        st = -ts5 * cx[5] + ts6 - ts7 * cx[3] + ts8 * cx[4];
        out[9] = ct + st;
        out[10] = ct - st;

        ct = tc1 * cx[2] - tc2 + tc3 * cx[0] - tc4 * cx[1];
        st = ts5 * cx[3] - ts6 + ts7 * cx[4] - ts8 * cx[5];
        out[13] = ct + st;
        out[14] = ct - st;
    }
    {
        let ts1 = in_[8] - in_[0];
        let ts3 = in_[6] - in_[2];
        let ts4 = in_[5] - in_[3];
        let tc5 = in_[17] + in_[9];
        let mut tc6 = in_[16] + in_[10];
        let tc7 = in_[15] + in_[11];
        let tc8 = in_[14] + in_[12];

        out[0] = (tc5 + tc7 + tc8) + (tc6 + in_[13]);
        ct = (tc5 + tc7 + tc8) * cx[7] - (tc6 + in_[13]);
        st = (ts1 - ts3 + ts4) * cx[6];
        out[11] = ct + st;
        out[12] = ct - st;

        let ts2 = (in_[7] - in_[1]) * cx[6];
        tc6 = in_[13] - tc6 * cx[7];
        ct = tc5 * cx[3] - tc6 + tc7 * cx[4] + tc8 * cx[5];
        st = ts1 * cx[2] + ts2 + ts3 * cx[0] + ts4 * cx[1];
        out[3] = ct + st;
        out[4] = ct - st;

        ct = -tc5 * cx[5] + tc6 - tc7 * cx[3] - tc8 * cx[4];
        st = ts1 * cx[1] + ts2 - ts3 * cx[2] - ts4 * cx[0];
        out[7] = ct + st;
        out[8] = ct - st;

        ct = -tc5 * cx[4] + tc6 - tc7 * cx[5] - tc8 * cx[3];
        st = ts1 * cx[0] - ts2 + ts3 * cx[1] - ts4 * cx[2];
        out[15] = ct + st;
        out[16] = ct - st;
    }
}

/// Port of `mdct_sub48()` (newmdct.c, declared in newmdct.h):
/// filterbank + MDCT for one frame. `w0`/`w1` are the per-channel
/// PCM buffers (C `const sample_t *`); each granule consumes 576
/// samples starting at [`SUBBAND_LOOKBACK`], and `window_subband`
/// reads up to 224 samples past each 32-sample step, so each
/// buffer must span `SUBBAND_LOOKBACK + mode_gr * 576 + 224`
/// samples, as the C caller's `mfbuf` window does. Results land in
/// `gfc.l3_side.tt[gr][ch].granule.xr`; the subband history in
/// `gfc.sv_enc.sb_sample` is updated for the next frame.
///
/// Scalar path only: the NEON 4-band-parallel long-block branch is
/// skipped (see module docs).
pub fn mdct_sub48(gfc: &mut LameInternalFlags, w0: &[sample_t], w1: &[sample_t]) {
    let channels_out = gfc.cfg.channels_out;
    let mode_gr = gfc.cfg.mode_gr;
    let tantab_l = &win[SHORT_TYPE as usize][TANTAB_L_OFFSET..TANTAB_L_OFFSET + 9];
    let ca = &win[SHORT_TYPE as usize][CA_OFFSET..CA_OFFSET + 8];
    let cs = &win[SHORT_TYPE as usize][CS_OFFSET..CS_OFFSET + 8];
    // Split the state the C code reaches through gfc->cfg / sv_enc /
    // l3_side into disjoint borrows.
    let LameInternalFlags {
        sv_enc: esv,
        l3_side,
        ..
    } = gfc;

    let mut wk = w0;
    let mut wk_off = SUBBAND_LOOKBACK;
    // thinking cache performance, ch->gr loop is better than gr->ch loop
    for ch in 0..channels_out {
        let ch = ch as usize;
        for gr in 0..mode_gr {
            let gr = gr as usize;
            let gi = &mut l3_side.tt[gr][ch];
            let mdct_enc = &mut gi.granule.xr;
            let mixed_block_flag = gi.granule.mixed_block_flag;
            let block_type = gi.granule.block_type;

            for k in 0..SUBBAND_SAMPLES / 2 {
                let row = 2 * k;
                window_subband(wk, wk_off, &mut esv.sb_sample[ch][1 - gr][row]);
                window_subband(
                    wk,
                    wk_off + SBLIMIT,
                    &mut esv.sb_sample[ch][1 - gr][row + 1],
                );
                wk_off += 2 * SBLIMIT;
                // Compensate for inversion in the analysis filter
                for band in (1..SBLIMIT).step_by(2) {
                    esv.sb_sample[ch][1 - gr][row + 1][band] *= -1.0;
                }
            }

            // Perform imdct of 18 previous subband samples
            // + 18 current subband samples
            for band in 0..SBLIMIT {
                let base = band * SUBBAND_SAMPLES;
                let mut type_ = block_type;
                if mixed_block_flag != 0 && band < 2 {
                    type_ = NORM_TYPE;
                }
                if (esv.amp_filter[band] as f64) < 1e-12 {
                    mdct_enc[base..base + SUBBAND_SAMPLES].fill(0.0);
                } else {
                    if esv.amp_filter[band] < 1.0 {
                        for k in 0..SUBBAND_SAMPLES {
                            esv.sb_sample[ch][1 - gr][k][order[band]] *= esv.amp_filter[band];
                        }
                    }
                    if type_ == SHORT_TYPE {
                        let wtab = &win[SHORT_TYPE as usize];
                        for k in -(NS as i32) / 4..0 {
                            let w = wtab[(k + 3) as usize];
                            let band0 = |row: i32| esv.sb_sample[ch][gr][row as usize][order[band]];
                            let band1 =
                                |row: i32| esv.sb_sample[ch][1 - gr][row as usize][order[band]];
                            mdct_enc[base + (k * 3 + 9) as usize] = band0(9 + k) * w - band0(8 - k);
                            mdct_enc[base + (k * 3 + 18) as usize] =
                                band0(14 - k) * w + band0(15 + k);
                            mdct_enc[base + (k * 3 + 10) as usize] =
                                band0(15 + k) * w - band0(14 - k);
                            mdct_enc[base + (k * 3 + 19) as usize] =
                                band1(2 - k) * w + band1(3 + k);
                            mdct_enc[base + (k * 3 + 11) as usize] =
                                band1(3 + k) * w - band1(2 - k);
                            mdct_enc[base + (k * 3 + 20) as usize] =
                                band1(8 - k) * w + band1(9 + k);
                        }
                        mdct_short(&mut mdct_enc[base..base + SUBBAND_SAMPLES]);
                    } else {
                        let mut work = [0.0 as FLOAT; SUBBAND_SAMPLES];
                        for k in -(NL as i32) / 4..0 {
                            let a = win[type_ as usize][(k + 27) as usize]
                                * esv.sb_sample[ch][1 - gr][(k + 9) as usize][order[band]]
                                + win[type_ as usize][(k + 36) as usize]
                                    * esv.sb_sample[ch][1 - gr][(8 - k) as usize][order[band]];
                            let b = win[type_ as usize][(k + 9) as usize]
                                * esv.sb_sample[ch][gr][(k + 9) as usize][order[band]]
                                - win[type_ as usize][(k + 18) as usize]
                                    * esv.sb_sample[ch][gr][(8 - k) as usize][order[band]];
                            work[(k + 9) as usize] = a - b * tantab_l[(k + 9) as usize];
                            work[(k + 18) as usize] = a * tantab_l[(k + 9) as usize] + b;
                        }
                        mdct_long(&mut mdct_enc[base..base + SUBBAND_SAMPLES], &work);
                    }
                }
                // Perform aliasing reduction butterfly
                if type_ != SHORT_TYPE && band != 0 {
                    for k in (0..8).rev() {
                        let bu = mdct_enc[base + k] * ca[k] + mdct_enc[base - 1 - k] * cs[k];
                        let bd = mdct_enc[base + k] * cs[k] - mdct_enc[base - 1 - k] * ca[k];
                        mdct_enc[base - 1 - k] = bu;
                        mdct_enc[base + k] = bd;
                    }
                }
            }
        }
        wk = w1;
        wk_off = SUBBAND_LOOKBACK;
        if mode_gr == 1 {
            esv.sb_sample[ch][0] = esv.sb_sample[ch][1];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SAMPLES_PER_GRANULE;

    /// Deterministic pseudo-random signal in [-1, 1).
    fn test_signal(n: usize, seed: u32) -> Vec<FLOAT> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 8) as FLOAT / (1u32 << 24) as FLOAT * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn enwindow_table_shape_and_spot_values() {
        assert_eq!(enwindow.len(), 285);
        assert!(enwindow.iter().all(|v| v.is_finite()));
        // The two plain (unscaled) entries of the first 18-group.
        assert_eq!(enwindow[16], 9.063471690191471e-01);
        assert_eq!(enwindow[17], 1.960342806591213e-01);
        // First scaled entry: -4.77e-07 * 0.740951125354959 / 2.384e-06.
        let expect = (-4.77e-07f64 * 0.740951125354959 / 2.384e-06) as FLOAT;
        assert_eq!(enwindow[0], expect);
    }

    #[test]
    fn win_short_row_and_alias_tables() {
        // Short window rises over its three stored values.
        let s = &win[SHORT_TYPE as usize];
        assert!(s[0] > 0.0 && s[0] < s[1] && s[1] < s[2] && s[2] < 1.0);
        // ca/cs form a rotation: ca^2 + cs^2 == 1 per butterfly.
        for k in 0..8 {
            let ca = s[CA_OFFSET + k] as f64;
            let cs = s[CS_OFFSET + k] as f64;
            assert!((ca * ca + cs * cs - 1.0).abs() < 1e-6, "k={k}");
        }
        // Long/short windows are the folded near-zero residue.
        assert!(win[0].iter().all(|v| v.abs() < 1e-10));
        assert!(win[3].iter().all(|v| v.abs() < 1e-10));
    }

    #[test]
    fn order_is_a_permutation() {
        let mut seen = [false; SBLIMIT];
        for &o in &order {
            assert!(!seen[o]);
            seen[o] = true;
        }
        assert!(seen.iter().all(|&v| v));
    }

    #[test]
    #[allow(clippy::explicit_counter_loop)] // C increments x1/x2/wp beside i
    fn window_subband_zero_and_linear() {
        let x = test_signal(1024, 0x1234_5678);
        let zero = vec![0.0; 1024];
        let mut a = [1.0; SBLIMIT];
        window_subband(&zero, SUBBAND_LOOKBACK, &mut a);
        assert!(a.iter().all(|&v| v == 0.0));

        let mut a1 = [0.0; SBLIMIT];
        window_subband(&x, SUBBAND_LOOKBACK, &mut a1);
        assert!(a1.iter().all(|v| v.is_finite()));
        assert!(a1.iter().any(|&v| v != 0.0));
        // Scaling the input by 2 scales every subband by exactly 2
        // (power-of-two scaling is rounding-free in binary FP).
        let x2: Vec<FLOAT> = x.iter().map(|v| v * 2.0).collect();
        let mut a2 = [0.0; SBLIMIT];
        window_subband(&x2, SUBBAND_LOOKBACK, &mut a2);
        for k in 0..SBLIMIT {
            assert_eq!(a2[k], a1[k] * 2.0, "band {k}");
        }
    }

    #[test]
    fn mdct_long_zero_and_linear() {
        let mut out = [1.0; SUBBAND_SAMPLES];
        mdct_long(&mut out, &[0.0; SUBBAND_SAMPLES]);
        assert!(out.iter().all(|&v| v == 0.0));

        let x = test_signal(SUBBAND_SAMPLES, 0x0bad_f00d);
        let mut o1 = [0.0; SUBBAND_SAMPLES];
        mdct_long(&mut o1, &x);
        assert!(o1.iter().all(|v| v.is_finite()));
        assert!(o1.iter().any(|&v| v != 0.0));
        let x2: Vec<FLOAT> = x.iter().map(|v| v * 2.0).collect();
        let mut o2 = [0.0; SUBBAND_SAMPLES];
        mdct_long(&mut o2, &x2);
        for k in 0..SUBBAND_SAMPLES {
            assert_eq!(o2[k], o1[k] * 2.0, "bin {k}");
        }
    }

    #[test]
    fn mdct_short_zero_and_linear() {
        let mut inout = [0.0; SUBBAND_SAMPLES];
        mdct_short(&mut inout);
        assert!(inout.iter().all(|&v| v == 0.0));

        let x = test_signal(SUBBAND_SAMPLES, 0xfeed_face);
        let mut a = x.clone();
        mdct_short(&mut a);
        assert!(a.iter().all(|v| v.is_finite()));
        let mut b: Vec<FLOAT> = x.iter().map(|v| v * 2.0).collect();
        mdct_short(&mut b);
        for k in 0..SUBBAND_SAMPLES {
            assert_eq!(b[k], a[k] * 2.0, "bin {k}");
        }
    }

    #[test]
    fn mdct_sub48_smoke_long_and_short() {
        // Sine-ish PCM with the lookback history the C caller keeps.
        let n = SUBBAND_LOOKBACK + 2 * SAMPLES_PER_GRANULE + 512;
        let w: Vec<sample_t> = (0..n)
            .map(|i| ((i as f64) * 0.11).sin() as FLOAT * 8000.0)
            .collect();
        for block_type in [NORM_TYPE, SHORT_TYPE] {
            let mut gfc = LameInternalFlags::default();
            gfc.cfg.channels_out = 1;
            gfc.cfg.mode_gr = 2;
            gfc.sv_enc.amp_filter = [1.0; SBLIMIT];
            for tt_gr in &mut gfc.l3_side.tt {
                tt_gr[0].granule.block_type = block_type;
            }
            mdct_sub48(&mut gfc, &w, &w);
            for tt_gr in &gfc.l3_side.tt {
                let xr = &tt_gr[0].granule.xr;
                assert!(xr.iter().all(|v| v.is_finite()), "type {block_type}");
                assert!(xr.iter().any(|&v| v != 0.0), "type {block_type}");
            }
        }
        // amp_filter zero (calloc state) zeroes every granule.
        let mut gfc = LameInternalFlags::default();
        gfc.cfg.channels_out = 1;
        gfc.cfg.mode_gr = 2;
        mdct_sub48(&mut gfc, &w, &w);
        assert!(gfc.l3_side.tt[0][0].granule.xr.iter().all(|&v| v == 0.0));
    }
}
