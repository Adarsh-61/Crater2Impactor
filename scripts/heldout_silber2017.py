"""Held-out test of the collapse branch against Silber et al. (2017) lunar iSALE runs with known impactors.

Set aside in advance: the table was not used to set any constant of the collapse model.
Target fixed as competent rock (intact granite, cohesion 10 MPa); impactor density 3310 kg/m3 (dunite, implied by the
tabulated kinetic energies). Two observation sets: (A) the speed known to 1 % and vertical incidence known; (B) the
final diameter alone with the default asteroidal priors. Hydrocode truth: this tests consistency with iSALE, not the Moon.
Run: PYTHONPATH=src .venv/bin/python scripts/heldout_silber2017.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from c2i.engine import EventData, ModelForm, infer_crater  # noqa: E402
from c2i.engine.targets import SiteContext  # noqa: E402

RHO_I = 3310.0
SITE = SiteContext(fixed_class=2, label="competent rock (granite analogue)")


def run(model, label):
    rows = json.loads((REPO / "data/validation/silber2017_isale_lunar.json").read_text())["rows"]
    out = []
    for i, r in enumerate(rows):
        d = r["final_diameter_km"] * 1e3
        lm_true = math.log10(math.pi / 6 * r["impactor_diameter_m"] ** 3 * RHO_I)
        res = {}
        for name, ev in (("A_speed_angle_known", EventData(velocity_m_s=r["velocity_km_s"] * 1e3, velocity_sigma_rel=0.01,
                                                          elev_deg=89.5, elev_sigma_deg=0.5)),
                         ("B_diameter_only", None)):
            q = infer_crater(d, 0.03, site=SITE, model=model, event=ev, populations={"asteroidal": 1.0}, seed=1000 + i,
                             want_samples=False)["quantities"]["log10_mass_kg"]
            res[name] = {"q05": q["q05"], "median": q["median"], "q95": q["q95"],
                         "inside90": bool(q["q05"] <= lm_true <= q["q95"]), "error": q["median"] - lm_true}
        out.append({"run": r["run"], "final_diameter_km": r["final_diameter_km"], "log10_mass_true": lm_true, **res})
    summ = {}
    for name in ("A_speed_angle_known", "B_diameter_only"):
        e = np.array([o[name]["error"] for o in out])
        k = sum(o[name]["inside90"] for o in out)
        summ[name] = {"inside90": f"{k}/{len(out)}", "median_error_dex": float(np.median(e)),
                      "mean_error_dex": float(e.mean()), "rms_error_dex": float(np.sqrt(np.mean(e**2)))}
    return {"model": label, "summary": summ, "rows": out}


if __name__ == "__main__":
    res = [run(ModelForm(), "release 2.2 (collapse + NEOMOD3)"), run(ModelForm.generation_2_1(), "release 2.1 (simple only)")]
    (REPO / "results/heldout_silber2017.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(r["model"], json.dumps(r["summary"], indent=1))
