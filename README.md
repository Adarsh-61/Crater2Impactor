# Crater2Impactor

**Impactor Parameter Estimation from Lunar Impact Craters**

Crater2Impactor (C2I) works out what a lunar crater can tell us about the body that made it, and says plainly what it cannot.

**Live web app: https://crater2impactor.vercel.app**

A crater's rim diameter fixes one combination of the impactor's mass and speed. It does not fix the speed itself, the impact angle, the impactor's density or the strength of the ground. C2I therefore computes a full Bayesian posterior under assumptions that are stated openly and can be changed. Every result is labelled by how well the crater constrains it, and independent measurements (a known speed, angle or mass, an impact-flash energy, an ejecta pattern, or a basin's crustal-thinning diameter) can be added to narrow it.

## Release 2.2

- **Large craters and basins.** Above an uncertain onset of 10.6 to 17 km the final rim is widened by a collapse step, D = D_s (D_s/D*)^η, with the exponent η drawn uniformly from 0.24 to 0.39. That range is calibrated on three sets of lunar hydrocode simulations and checked on a fourth set that was held out (Silber et al. 2017). Basins can also use the crustal-thinning diameter mapped by GRAIL (Miljković et al. 2016).
- **Asteroid mass prior.** Asteroidal impactors now follow the debiased NEOMOD3 size distribution (Nesvorný et al. 2024) instead of a single power law.
- **Web interface.** All five pages were rewritten in plain language. Every result is given as a posterior median with a 90% credible range, uncertainties are shown in dex together with the equivalent factor, and the tables and charts work on phones.

## The web interface

The web app runs at https://crater2impactor.vercel.app. To run it locally:

```bash
.venv/bin/python -m uvicorn app.server_v2:app --port 8000
```

Then open http://localhost:8000. The five pages are:

- **Inverse Model:** enter a crater (and any extra measurements) and get the posterior for the impactor.
- **Forward Model:** choose an impactor and see the crater it would make.
- **Validation:** every test of the model against simulations, laboratory craters and real lunar impacts.
- **Method:** how the calculation works, its assumptions and its limits.
- **Feedback:** questions, corrections and suggestions.

The same calculations are available as a JSON API: `POST /api/v2/infer`, `POST /api/v2/forward`, `POST /api/v2/forward_point`, `GET /api/v2/site`, `GET /api/v2/options`, `GET /api/v2/benchmarks`, `GET /api/v2/comparison` and `GET /api/v2/findings`.

## How it works

- **Crater scaling.** Holsapple's point-source (π-group) scaling law, with three published sets of constants kept separate: `lpi2007` (the LPI Lunar Impact Craters calculator), `holsapple2003` (Holsapple's theory document) and `impacts2022` (Holsapple's IMPACTS program). The impact-angle law, the impactor-density exponent ν and a 0.10 dex scatter of real craters about the law are carried as uncertainties, not fixed.
- **The ground.** A loose regolith layer over either fractured highland crust or mare basalt. The regolith thickness is drawn from published measurements, and the location decides between mare and highland. For each possible impactor the crater forms in the regolith while that crater stays shallow, in the rock below otherwise, and at the switch in between. The forward and the inverse calculations use this same rule.
- **Impactor populations.** Declared priors for asteroids, sporadic meteoroids, secondary-crater fragments and spacecraft. Asteroid masses follow NEOMOD3; meteoroids follow the Brown et al. (2002) slope.
- **Inference.** Importance sampling directly on the set of impactors that reproduce the crater: for each draw of the unknown quantities the scaling law is solved for the mass. Measured speeds, angles, ejecta patterns and flash energies get their own sampling proposals, so that a measurement far out in a prior's tail still gives a usable sample. A deterministic convolution method replaces sampling where it is exact (a fixed ground type, or craters far from the layered regime).
- **Honest failure.** A result is marked unreliable, with the reason, when the effective sample is too small, when the posterior runs into the numerical mass limit, or when a measured speed, angle, mass or flash energy conflicts with the crater (predictive p < 10⁻³).

The full formulation, with every assumption and its source, is in [`docs/SCIENCE.md`](docs/SCIENCE.md).

## Installation

Python 3.11 or later.

```bash
python -m venv .venv
```

```bash
.venv/bin/python -m pip install -e ".[serve,test]"
```

The engine needs only NumPy and SciPy. `serve` adds the web server, and `test` adds the packages the benchmark scripts use.

## Using the engine from Python

```python
from c2i.engine import EventData, infer_crater
from c2i.engine.lunar_context import site_context

r = infer_crater(30.0, 0.03, site=site_context(-3.0, -23.0))
print(r["quantities"]["log10_mass_kg"])        # median, q05, q95, status, ...

ev = EventData(velocity_m_s=2500.0, elev_deg=60.0)   # e.g. a known spacecraft impact
r = infer_crater(14.0, 0.04, populations={"artificial": 1.0}, event=ev)
```

The forward direction (impactor to crater) is `c2i.engine.forward.forward_predict`.

## Data

Everything needed to run the code and reproduce the published results is in `data/`. The two external archives needed only to rebuild the lunar context grid are listed, with sources, versions and checksums, in [`DATA_MANIFEST.md`](DATA_MANIFEST.md).

## Reproducing the benchmarks

```bash
PYTHONPATH=src .venv/bin/python scripts/run_benchmarks_v2.py
```

```bash
.venv/bin/python scripts/write_validation_doc.py
```

The first script writes `results/benchmarks_v2.json`, with the checksums of the engine files, the seeds and the software versions. The second renders [`docs/VALIDATION.md`](docs/VALIDATION.md) from it. The recorded checksums show whether the results file was produced by the current code.

## What the validation shows, and what it does not

The evidence comes in three kinds, kept separate.

**1. Real impacts with an independently known impactor.**
- **Laboratory craters (block L).** Dry-sand craters recover the scaling exponent μ = 0.395 (90%: 0.384 to 0.410; published 0.41). The shipped regolith constants predict craters in three granular materials they were not fitted to (10 shots): mean offset −0.03 dex, RMS 0.07 dex, 10 of 10 inside the 90% range.
- **Lunar spacecraft impacts (block P, 11 events).** Predicted crater diameters: median offset +0.02 dex, RMS 0.045 dex, 11 of 11 inside the 90% range. Mass with speed and angle known: median error +0.08 dex, RMS 0.17 dex, 11 of 11 inside. The ranges are about 2 to 3 times wider than these errors need. All 11 events were examined while the model was built, and all are slow, hollow vehicles.

**2. Natural lunar observations without a known impactor.**
- **New craters (block W).** With an independent bolide flux and no tuning, the three constant sets predict 22 to 33 new craters of 7 m and larger, against 34 found in repeat LROC images.
- **Impact flashes with craters.** These are consistency checks only, because the mass follows from the flash through an assumed luminous efficiency.

**3. Simulated and numerical checks.**
- On 399 simulated craters, averaged over the three constant sets, the 90% ranges contain the true mass in 92% of cases, the energy in 88% and the speed in 90% (0.84 to 0.94 for each set on its own).
- The sampler agrees with an independent sampler of the forward model to within 0.008 dex (block M). Robustness when the assumptions are wrong is tested in block R.

These checks show that the code computes its stated model correctly. They say nothing about the real Moon.

**Known limits.**
- **Mass accuracy for natural impactors is not validated.** No natural impactor has an independently known mass. Every real test uses either hollow spacecraft at 2.4 to 2.7 km/s or gram-scale laboratory projectiles (0.5 to 7.3 km/s), not compact natural bodies at about 20 km/s.
- **Assumptions no data can test yet.** The scaling constants for fractured rock and the thickness of the highland regolith are stated assumptions. For craters of 30 to 100 m they move the mass by up to about 0.2 dex.
- **Sampling noise under tension.** When a flash or a precise mass measurement disagrees with the crater, the effective sample can fall to a few hundred of the 30,000 draws, and quantiles then move by up to about 0.04 dex between runs. The effective sample size is reported, and low values are flagged or marked unreliable.
- **What a diameter cannot tell.** Speed, angle and impactor density come from the prior when only a diameter is given. Grazing and very slow impacts are flagged as outside the tested range.
- **Complex craters and basins.** The collapse step is calibrated on hydrocode simulations, not on craters with known impactors (none exists above about 1 km). The held-out simulations cover only 10 to 26 km; above that there is no independent test. The simulation sets disagree by about 0.1 dex in impactor diameter at 100 km, and the narrower range from the literature failed a test that was fixed before the data were seen ([`docs/SCIENCE.md`](docs/SCIENCE.md) §3.4). Above about 300 km the Moon's thermal state at the time of impact is not modelled in the rim route, and above 1000 km results are marked unreliable.
- **Speed of small impactors.** Fireball data put the lunar impact speed of metre-scale bodies at 13 to 15 km/s, below the 18 km/s median of the asteroid prior. The prior is unchanged because no measured speed distribution exists for 5 to 30 m bodies, so masses of small craters from the diameter alone may be slightly low.

## Repository layout

- `src/c2i/engine/`: scaling packages, ground model, impactor populations, observation models, sampler, deterministic backend and inference.
- `app/`: the FastAPI service (`api_v2.py`, `server_v2.py`) and the web pages (`static/`).
- `scripts/`: benchmarks (`run_benchmarks_v2.py`, `validation_v2.py`), report rendering and the lunar-context builder.
- `data/`: lunar context grid, validation datasets and the laboratory compilation.
- `results/`: benchmark results and the research findings shown on the Validation page.
- `docs/`: scientific formulation, the generated validation report and notes on other planetary bodies.
- `research/otfmpe/`: the earlier neural approach (OT-FMPE), retrained on the current engine's physics and compared with it; results in `results/otfmpe_comparison/`. Research code, not used by the web application.

## Citation and licence

See [`CITATION.cff`](CITATION.cff) and [`LICENSE`](LICENSE) (MIT). Third-party data keep their own licences and sources ([`DATA_MANIFEST.md`](DATA_MANIFEST.md)).
