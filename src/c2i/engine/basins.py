"""Basin observable: the GRAIL crustal-thinning diameter and its thermal-state-dependent link to the impactor.

For lunar basins the topographic rim is a poor record of the impact, and "there is no evidence that transient
craters can be confidently related to any topographic expressions" (Miljkovic et al. 2016, JGR Planets 121, 1695;
HAL hal-02458623, full text read). The observable they use is D_thin, "twice the distance from the basin center to
the point where the crustal thickness is equal to the preimpact crustal thickness", measured in GRAIL
crustal-thickness models. From iSALE-2D vertical impacts (impactor diameter L = 15-90 km, speed 10 or 17 km/s,
crust 30-60 km) they fit, per thermal state of the target (their Table 1):

    C = A2 * D_thin^b2,   C = L * v^0.58   (L in km, v in km/s, D_thin in km)

    cold (farside analogue)                      A2 = 2.11, b2 = 0.85
    intermediate (nearside outside the PKT)      A2 = 0.35, b2 = 1.12
    hot (Procellarum KREEP Terrane)              A2 = 0.04, b2 = 1.45

Checks: the fits reproduce the paper's Table 2 values for Orientale (C = 271 at D_thin = 380 km) and Moscoviense;
for Imbrium they are 3-4 % low (coefficient rounding). Thermal state changes D_thin for a fixed impactor by a factor
1.45-2.3 (hot against cold), while the transient crater changes by <= 5 % (Potter et al. 2015).

Observation model used here (an assumption, stated): log10 D_thin_obs = log10 D_thin(C, class) + e, with
e ~ N(0, sigma^2), sigma^2 = log10(1 + sigma_rel)^2 + SIGMA_FIT_DEX^2. sigma_rel = 0.10 is the paper's conservative
measurement uncertainty; SIGMA_FIT_DEX = 0.05 dex covers the unpublished regression scatter (coefficient rounding
3-4 %; their mu 0.55-0.60 changes C by up to 10 %, i.e. ~0.04 dex in D_thin). An unknown thermal class is
integrated out exactly with the declared class weights. The maps hold for vertical impacts only; the angle enters
the crater through the engine's own law, not through these maps.

Role: development data (the maps define the likelihood). Basins in Miljkovic Table 2 are therefore not a test.
"""

from __future__ import annotations

import math

import numpy as np

THERMAL_CLASSES = ("cold", "intermediate", "hot")
MILJKOVIC_A2B2 = {"cold": (2.11, 0.85), "intermediate": (0.35, 1.12), "hot": (0.04, 1.45)}
SIGMA_FIT_DEX = 0.05
CALIBRATED_L_KM = (15.0, 90.0)
C_VELOCITY_EXPONENT = 0.58


def log10_coupling(log10_diameter_m, velocity_m_s):
    """log10 C with C = L[km] * v[km/s]^0.58."""
    return (np.asarray(log10_diameter_m) - 3.0) + C_VELOCITY_EXPONENT * (np.log10(np.asarray(velocity_m_s)) - 3.0)


def predicted_log10_dthin_km(log10_c, thermal_class: str):
    a2, b2 = MILJKOVIC_A2B2[thermal_class]
    return (np.asarray(log10_c) - math.log10(a2)) / b2


def thermal_weights(thermal_class: str | None) -> dict[str, float]:
    if thermal_class is None:
        return {k: 1.0 / 3.0 for k in THERMAL_CLASSES}
    if thermal_class not in THERMAL_CLASSES:
        raise ValueError(f"thermal_class must be one of {THERMAL_CLASSES} or None")
    return {thermal_class: 1.0}


def dthin_loglik(log10_diameter_m, velocity_m_s, dthin_km: float, sigma_rel: float = 0.10,
                 thermal_class: str | None = None):
    """Natural-log likelihood of an observed crustal-thinning diameter per draw (thermal class marginalised)."""
    sd = math.hypot(math.log10(1.0 + sigma_rel), SIGMA_FIT_DEX)
    lc = log10_coupling(log10_diameter_m, velocity_m_s)
    y = math.log10(dthin_km)
    terms = [math.log(w) - 0.5 * ((y - predicted_log10_dthin_km(lc, k)) / sd) ** 2
             - math.log(sd * math.sqrt(2.0 * math.pi))
             for k, w in thermal_weights(thermal_class).items()]
    return np.logaddexp.reduce(np.vstack(terms), axis=0) if len(terms) > 1 else terms[0]


def class_posterior(log10_diameter_m, velocity_m_s, weights, dthin_km, sigma_rel=0.10, thermal_class=None):
    """Posterior probability of each thermal class given the weighted draws."""
    sd = math.hypot(math.log10(1.0 + sigma_rel), SIGMA_FIT_DEX)
    lc = log10_coupling(log10_diameter_m, velocity_m_s)
    w = np.asarray(weights) / np.sum(weights)
    out = {}
    for k, pk in thermal_weights(thermal_class).items():
        out[k] = pk * np.exp(-0.5 * ((math.log10(dthin_km) - predicted_log10_dthin_km(lc, k)) / sd) ** 2)
    tot = sum(out.values())
    return {k: float(np.sum(w * v / np.where(tot > 0, tot, 1.0))) for k, v in out.items()}
