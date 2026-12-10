"""Collapse of the transient cavity into the final crater: simple bowls and complex craters.

The point-source law (packages.py) gives the transient volume and, through the simple-crater chain
D_simple = rim_factor * 2 Kr V^(1/3), the rim diameter of a simple bowl. Larger craters collapse: wall slumping,
terracing and central uplift widen the final rim. Every published lunar relation has the form
D_final = A * D_tr^(1 + eta) * D*^(-eta) (Johnson et al. 2016, Icarus 271, 350, Eq. 2 and Table 1). This module
uses Holsapple's form (Holsapple 1993; restated in IMPACTS, Holsapple 2022, arXiv:2203.07476; the LPI calculator's
complex branch), written on the simple-equivalent rim so that it is continuous at the onset:

    D_final = D_simple                                 for D_simple <= D*
    D_final = D_simple * (D_simple / D*)^eta           for D_simple >  D*

In log10 form s_final = s_simple + eta * max(0, s_simple - s_star). Holsapple's coefficient 1.33 against the
simple 1.3 (a 0.01 dex step at the onset) is dropped so that the map is continuous and strictly increasing:
every final size then has exactly one simple-equivalent size, and the inverse sampler's one-solution fibre is
preserved. The 0.01 dex is far inside the 0.10 dex model-form scatter.

Uncertain parameters (drawn per draw, integrated out by the sampler):

* eta ~ U(0.24, 0.39) (release 2.2). eta here is an effective exponent of the engine's own chain: it maps the
  simple-equivalent rim of the three constants sets (averaged with the target priors) to the final rim. It is not
  the final-versus-transient exponent of the literature (Holsapple 0.086, McKinnon & Schenk 0.13, Croft 0.18),
  because the simple-equivalent rims of the constants sets differ by up to 0.07 dex at 100 km. Rule (fixed before
  the checks): for each lunar hydrocode suite with open data above the onset, the single eta at which the mean
  residual of the full engine predictive is zero; the prior spans the suites. Davison & Collins (2022) iSALE-3D
  0.242; Li & Yue (2026) SALEc-2D, the two parameter groups the authors selected, 0.365; Rajsic et al. (2024)
  iSALE Melosh model, 0.389. These three suites are DEVELOPMENT data. Held out: Silber et al. (2017), 10-26 km
  (bias -0.07 dex, 32/32 inside 90 %). No held-out test exists above 26 km. Observational check (dated craters
  <= 290 Myr x NEOMOD3 rates, seen before): log-likelihood +1.3 against the release 2.1 prior.
  Release 2.1 used U(0.05, 0.13) (ETA_RANGE_2_1; ModelForm.release_2_1_collapse()); a pre-registered test on two
  held-out lunar suites rejected it (rims 0.13-0.22 dex too small above ~30 km).
  Gravity transfer of this effective exponent is NOT established: on Earth-gravity runs the zero-residual values
  are lower (0.20 and 0.27). Only the Moon is supported.
* D* (rim onset) ~ log-uniform(10.6 km, 17 km) on the Moon: Pike's (1977) first onset of complex features,
  10.6 km (Holsapple 2022), to the highland simple-to-transitional diameter of Krüger et al. (2018, JGR Planets
  123, 2667; 5,505 fresh craters; mare 14 km). Scaled by 1/g for other gravities (LPI: D* proportional to 1/g).

Collapse is taken as independent of impact speed and angle: final diameters agree within 4.5 % over 6-20 km/s at
matched coupling (Silber et al. 2017, arXiv:1704.04247) and angle effects on enlargement are minor (Davison &
Collins 2022).

The simple-crater chain is unchanged. Hydrocode craters suggest a smaller D/V^(1/3) (2.58-2.71 against the
chain's 2.86), but those runs are over-deep without dilatancy and use another transient definition, while the
chain itself is validated on held-out laboratory craters (RMS 0.07 dex) and lunar spacecraft craters; the
difference (<= 0.04 dex) is inside the 0.10 dex model-form term.
"""

from __future__ import annotations

import math

import numpy as np

ETA_RANGE = (0.24, 0.39)
ETA_RANGE_2_1 = (0.05, 0.13)   # release 2.1, rejected (see the module note); kept for reproduction
ONSET_RIM_M_MOON = (10_600.0, 17_000.0)
G_MOON = 1.62


def onset_range_m(gravity_m_s2: float = G_MOON, onset_rim_m=ONSET_RIM_M_MOON) -> tuple[float, float]:
    """Rim-diameter range of the simple-to-complex onset at the given gravity (D* proportional to 1/g)."""
    f = G_MOON / float(gravity_m_s2)
    return onset_rim_m[0] * f, onset_rim_m[1] * f


def may_collapse(s_hi: float, gravity_m_s2: float = G_MOON, onset_rim_m=ONSET_RIM_M_MOON) -> bool:
    """True when crater sizes up to log10 D = s_hi can reach the complex regime. Below it no collapse draws are made,
    so results for small craters are bit-identical to the simple-only model."""
    return s_hi > math.log10(onset_range_m(gravity_m_s2, onset_rim_m)[0])


def draw(n: int, rng: np.random.Generator, gravity_m_s2: float = G_MOON, eta_range=ETA_RANGE,
         onset_rim_m=ONSET_RIM_M_MOON) -> tuple[np.ndarray, np.ndarray]:
    """Per-draw (eta, s_star = log10 of the rim onset diameter)."""
    lo, hi = onset_range_m(gravity_m_s2, onset_rim_m)
    eta = rng.uniform(eta_range[0], eta_range[1], n)
    s_star = rng.uniform(math.log10(lo), math.log10(hi), n)
    return eta, s_star


def to_final(s_simple, eta, s_star):
    """log10 final rim diameter from the simple-equivalent log10 rim."""
    return s_simple + eta * np.maximum(0.0, s_simple - s_star)


def to_simple(s_final, eta, s_star):
    """Inverse of to_final (exact; the map is continuous and strictly increasing)."""
    return np.where(s_final > s_star, (s_final + eta * s_star) / (1.0 + eta), s_final)


def log_jacobian(s_final, eta, s_star):
    """ln |d s_simple / d s_final|: -ln(1 + eta) on the complex branch, 0 on the simple branch."""
    return np.where(s_final > s_star, -np.log1p(eta), 0.0)

