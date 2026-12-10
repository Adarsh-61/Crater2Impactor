"""Declared impactor populations (priors over velocity, density, angle, mass).

Each population is an explicit, swappable assumption. None is "the truth";
the engine reports results per population and as an envelope across them.

Velocity distributions are given as truncated log-normals with documented
provenance. They are approximations: the per-population summary statistics
that motivate them are recorded in ``source``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

LUNAR_ESCAPE_M_S = 2380.0


@dataclass(frozen=True)
class Population:
    key: str
    label: str
    source: str
    # velocity: truncated log-normal (median, sigma_ln, lo, hi) or log-uniform if sigma_ln <= 0
    u_median: float
    u_sigma_ln: float
    u_lo: float
    u_hi: float
    # impactor bulk density: log-uniform [lo, hi] with optional iron fraction
    delta_lo: float
    delta_hi: float
    iron_fraction: float = 0.0
    # elevation angle (deg above horizontal): "sin2" (isotropic flux) or uniform [lo, hi]
    angle_law: str = "sin2"
    elev_lo: float = 0.0
    elev_hi: float = 90.0
    hypervelocity: bool = True     # False -> point-source scaling outside validity
    artificial: bool = False       # spacecraft or rocket stage (opt-in domain)
    # power-law mass prior p(log10 m) proportional to 10^(-b log10 m). The meteoroid population uses the Brown et al.
    # (2002) cumulative slope 0.90 (fit for 1-10 m bodies, extrapolated outside it); with a flat prior the engine
    # overestimates the masses of Brown-law synthetic impactors by +0.50 dex. The asteroidal population uses the
    # NEOMOD3 shape below and keeps b = 0.90 for the release-2.1 power-law form. Spacecraft masses are designed and
    # secondaries have no calibrated fragment law, so both stay flat (b = 0).
    mass_prior_b: float = 0.0
    # shape of the default mass prior: "power" (10^(-b log10 m), b = mass_prior_b) or "neomod3" (the debiased NEO size
    # distribution, see neomod3_logpdf). mass_prior_b stays the power-law slope used by the "power" shape, by
    # ModelForm(mass_prior_b=...) overrides and by engine generation 2.1.
    mass_prior_shape: str = "power"

    # ---- velocity ---------------------------------------------------------
    def _z(self, u):
        return (np.log(u) - math.log(self.u_median)) / self.u_sigma_ln

    def sample_u(self, n, rng):
        if self.u_sigma_ln <= 0:
            return np.exp(rng.uniform(math.log(self.u_lo), math.log(self.u_hi), n))
        lo, hi = self._z(self.u_lo), self._z(self.u_hi)
        t = ndtr(lo) + rng.random(n) * (ndtr(hi) - ndtr(lo))
        return np.exp(math.log(self.u_median) + self.u_sigma_ln * ndtri(t))

    def logpdf_u(self, u):
        u = np.asarray(u, dtype=np.float64)
        inside = (u >= self.u_lo) & (u <= self.u_hi)
        us = np.where(inside, u, self.u_median)
        if self.u_sigma_ln <= 0:
            lp = -np.log(us) - math.log(math.log(self.u_hi / self.u_lo))
        else:
            z = self._z(us)
            lo, hi = self._z(self.u_lo), self._z(self.u_hi)
            lp = (-0.5 * z**2 - np.log(us) - math.log(self.u_sigma_ln)
                  - 0.5 * math.log(2 * math.pi) - math.log(ndtr(hi) - ndtr(lo)))
        return np.where(inside, lp, -np.inf)

    # ---- density ----------------------------------------------------------
    def logpdf_delta(self, delta):
        """Prior density of the impactor density (log-uniform stony part plus the uniform 7000-7900 kg/m3 iron part),
        per unit natural log of the density; -inf outside the support."""
        d = np.asarray(delta, dtype=np.float64)
        span = math.log(self.delta_hi / self.delta_lo)
        stony = np.where((d >= self.delta_lo) & (d <= self.delta_hi), (1.0 - self.iron_fraction) / span, 0.0)
        iron = np.where((d >= 7000.0) & (d <= 7900.0), self.iron_fraction * d / 900.0, 0.0) if self.iron_fraction > 0 else 0.0
        with np.errstate(divide="ignore"):
            return np.log(stony + iron)

    def sample_delta(self, n, rng):
        d = np.exp(rng.uniform(math.log(self.delta_lo), math.log(self.delta_hi), n))
        if self.iron_fraction > 0:
            iron = rng.random(n) < self.iron_fraction
            d = np.where(iron, rng.uniform(7000.0, 7900.0, n), d)
        return d

    # ---- angle ------------------------------------------------------------
    def logpdf_elev(self, elev_deg):
        """Normalised prior density of the elevation angle, per degree."""
        e = np.asarray(elev_deg, dtype=np.float64)
        if self.angle_law == "sin2":
            inside = (e > 0.0) & (e < 90.0)
            d = np.sin(np.radians(2.0 * np.where(inside, e, 45.0))) * math.pi / 180.0
            return np.where(inside, np.log(np.maximum(d, 1e-300)), -np.inf)
        inside = (e >= self.elev_lo) & (e <= self.elev_hi)
        return np.where(inside, -math.log(self.elev_hi - self.elev_lo), -np.inf)

    def sample_elev(self, n, rng):
        if self.angle_law == "sin2":
            # isotropic flux onto a plane: p(theta) = sin(2 theta), CDF = sin^2(theta)
            return np.degrees(np.arcsin(np.sqrt(rng.random(n))))
        return rng.uniform(self.elev_lo, self.elev_hi, n)


POPULATIONS: dict[str, Population] = {
    "asteroidal": Population(
        key="asteroidal",
        label="Asteroidal primary (NEO-derived)",
        source="Velocity: truncated log-normal, median 18 km/s, sigma_ln 0.35 "
               "(mean 19.1 km/s), bounded below by lunar escape speed; "
               "approximates the NEO-derived lunar impact-speed distribution "
               "(mean 19.7 km/s, Le Feuvre & Wieczorek 2011). Density: "
               "log-uniform 1.3-3.5 g/cc plus 4% iron (assumption). "
               "Angle: isotropic sin(2 theta). Mass: debiased NEO size distribution NEOMOD3 "
               "(Nesvorny et al. 2024, Table 2), piecewise power law with cumulative slopes 2.54/2.73/1.50/"
               "1.85/1.86/2.63 (1 m-30 km), converted to mass at 2500 kg/m3; engine 2.1 used b = 0.90 "
               "(Brown et al. 2002, fit for 1-10 m bodies).",
        u_median=18_000.0, u_sigma_ln=0.35, u_lo=LUNAR_ESCAPE_M_S, u_hi=72_000.0,
        delta_lo=1300.0, delta_hi=3500.0, iron_fraction=0.04, mass_prior_b=0.90, mass_prior_shape="neomod3",
    ),
    "meteoroid": Population(
        key="meteoroid",
        label="Sporadic meteoroid primary (cm-m bodies)",
        source="Assumption for small bodies seen as lunar impact flashes: "
               "log-normal median 20 km/s, sigma_ln 0.40; density log-uniform "
               "0.3-3.0 g/cc (cometary to stony). Angle: isotropic. Mass: power "
               "law b = 0.90 (Brown et al. 2002 slope, extrapolated to cm-m bodies).",
        u_median=20_000.0, u_sigma_ln=0.40, u_lo=LUNAR_ESCAPE_M_S, u_hi=72_000.0,
        delta_lo=300.0, delta_hi=3000.0, mass_prior_b=0.90,
    ),
    "secondary": Population(
        key="secondary",
        label="Secondary (ejecta fragment of a larger crater)",
        source="Velocities below lunar escape speed (log-uniform 0.2-2.38 km/s); "
               "fragment density 2.5-3.3 g/cc; elevation 10-45 deg (assumption). "
               "Point-source hypervelocity scaling is NOT validated below ~1 km/s "
               "(LPI 2007, IMPACTS 2022), so results are flagged.",
        u_median=1000.0, u_sigma_ln=0.0, u_lo=200.0, u_hi=LUNAR_ESCAPE_M_S,
        delta_lo=2500.0, delta_hi=3300.0, angle_law="uniform", elev_lo=10.0, elev_hi=45.0,
        hypervelocity=False,
    ),
    # Opt-in domain for known artificial impacts. Never part of the default. The priors
    # come from orbital mechanics and vehicle facts, not from the crater sizes:
    #   speed: impact from lunar orbit ~1.6-1.7 km/s (circular speed at the surface ~1.68 km/s);
    #   arrival from cislunar or heliocentric space sqrt(2.38^2 + v_inf^2) km/s with v_inf up to
    #   ~1.5 km/s gives <= ~2.8 km/s. Recorded impacts: 1.6 (GRAIL) to 2.67 km/s (Ranger 9).
    #   density: BULK density of the vehicle, 23 kg/m3 for an empty S-IVB (Plescia et al., as
    #   recorded for event G09 in data/validation/ground_truth_events.json) and ~25-33 kg/m3 for the
    #   LCROSS Centaur and Falcon 9 stages (mass / cylinder volume) up to compact probes (LADEE
    #   430 kg/m3, LROC post 822).
    # Development check (n = 5; the events had been examined before, so this is not held out):
    # diameter-only mass error 0.28 dex against 1.03 dex with the asteroidal prior; 0.15 dex with
    # the known angle.
    "artificial": Population(
        key="artificial",
        label="Artificial impactor (spacecraft or rocket stage)",
        source="Velocity log-uniform 1.6-2.9 km/s (lunar-orbit decay to arrival from cislunar "
               "space); bulk density log-uniform 20-1000 kg/m3 (hollow stages to compact probes); "
               "elevation uniform 5-90 deg. Hollow, elongated bodies lie outside the compact "
               "point-source calibration (IMPACTS 2022), so results are flagged.",
        u_median=2200.0, u_sigma_ln=0.0, u_lo=1600.0, u_hi=2900.0,
        delta_lo=20.0, delta_hi=1000.0, angle_law="uniform", elev_lo=5.0, elev_hi=90.0,
        artificial=True,
    ),
}


# ---- NEOMOD3 mass prior -----------------------------------------------------------------------------------------
# Nesvorny et al. (2024, Icarus; arXiv:2404.18805), NEOMOD3 Table 2, constant-albedo model (full text read): the
# debiased NEO size distribution is a six-segment spline with cumulative slopes beta_j = -d log N / d log D:
#   1-28 m 2.54 +- 0.03; 28-44 m 2.73 +- 0.03; 44-278 m 1.50 +- 0.02; 278-876 m 1.85 +- 0.03;
#   876-1389 m 1.86 +- 0.06; 1.389-30 km 2.63 +- 0.09.
# Used here as a continuous piecewise power law in N(>D) (the published spline smooths the slope changes; that
# smoothing is not reproduced). Per unit log10 D the density is beta_j N(>D) ln10, and per unit log10 m it is the
# same divided by 3, with D = (6 m / (pi rho_ref))^(1/3). The prior must depend on log10 m alone to keep the fibre
# weights and the evidence simple, so a reference bulk density of 2500 kg/m3 converts size to mass; the density
# spread (1300-3500 kg/m3) moves a break by at most 0.2 dex in mass against segment widths of 0.6-4 dex. Outside
# 1 m-30 km the end slopes are continued (flagged by infer.py). Below ~50 m the telescopic and bolide fluxes
# disagree by a factor ~4 in normalisation (NEOMOD3 Sect. 5.4); a normalisation does not change a per-crater
# posterior.
NEOMOD3_BREAKS_M = (28.0, 44.0, 278.0, 876.0, 1389.0)
NEOMOD3_BETA = (2.54, 2.73, 1.50, 1.85, 1.86, 2.63)
NEOMOD3_VALID_M = (1.0, 30_000.0)
NEOMOD3_RHO_REF = 2500.0


def _neomod3_log10_n(log10_d):
    """log10 N(>D) (arbitrary zero at the first break) of the continuous piecewise power law."""
    lb = np.log10(np.asarray(NEOMOD3_BREAKS_M))
    beta = np.asarray(NEOMOD3_BETA)
    anchor = np.zeros(len(beta))            # log10 N at the left edge of segment j (segment 0 anchored at lb[0])
    for j in range(1, len(beta)):
        anchor[j] = (0.0 if j == 1 else anchor[j - 1]) - beta[j - 1] * (lb[j - 1] - (lb[j - 2] if j > 1 else lb[0]))
    x = np.asarray(log10_d, dtype=np.float64)
    j = np.searchsorted(lb, x, side="right")
    left = np.where(j == 0, lb[0], lb[np.maximum(j - 1, 0)])
    return np.where(j == 0, -beta[0] * (x - lb[0]), anchor[j] - beta[j] * (x - left)), beta[j]


def mass_to_diameter_m(log10_m, rho=NEOMOD3_RHO_REF):
    return np.cbrt(6.0 * np.power(10.0, log10_m) / (math.pi * rho))


def neomod3_logpdf(log10_m):
    """Unnormalised natural-log density of log10 m under NEOMOD3 (see the note above)."""
    ld = np.log10(mass_to_diameter_m(np.asarray(log10_m, dtype=np.float64)))
    l10n, beta = _neomod3_log10_n(ld)
    return math.log(10.0) * l10n + np.log(beta)


def neomod3_local_b(log10_m) -> float:
    """Local power-law exponent b = beta / 3 of the NEOMOD3 prior per unit log10 m (used only to tilt proposals)."""
    ld = np.log10(mass_to_diameter_m(np.atleast_1d(np.asarray(log10_m, dtype=np.float64))))
    return float(np.asarray(_neomod3_log10_n(ld)[1])[0] / 3.0)
