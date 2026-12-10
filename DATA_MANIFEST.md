# Data manifest

Every dataset the code reads, where it comes from, and whether it is in the repository. The SHA-256 prefixes identify the versions used for the published results (`results/benchmarks_v2.json`).

## Included in the repository

| File | Content | Source | SHA-256 (first 16) |
|---|---|---|---|
| `data/lunar/lunar_context_grid.npz`, `data/lunar/lunar_context_meta.json` | 0.5° grid of mare fraction and regolith-thickness context; provenance and cross-validation | Built by `scripts/build_lunar_context.py` from the two external archives below | `04eef45234628027`, `f64fe9d364d68ab9` |
| `data/validation/spacecraft_impacts.json` | 11 lunar spacecraft impacts: known mass, speed and elevation, plus crater diameter (Block P) | NSSDC Apollo impact table; JPL technical reports TR 32-699/700/800 (Rangers); LROC featured sites and posts; Marshall et al. 2011 (LCROSS); Gray's trajectory pages and LROC post 1499 (Falcon 9 2025-010D). Source per event in its `source` field | `28cb1a33a73d1517` |
| `data/validation/ground_truth_events.json` | Earlier compilation of the same events, including the excluded GRAIL and LADEE impacts | As above | `706080b4214e2637` |
| `data/validation/flash_crater_pairs.json` | Lunar impact flashes with an identified new crater, with each source's photometric definition | Suggs et al. 2014 (Icarus 238, 23); Madiedo et al. 2014 (MNRAS 439, 2364) and 2019 (MNRAS 486, 3380); Sheward et al. 2022 (MNRAS 514, 4320) and 2025 (A&A 699, L3); Rizos et al. 2025; Robinson et al. 2014 (per pair in the file) | `31ae6e487ffd7cda` |
| `data/validation/new_crater_population.json` | New-crater counts and survey exposure (Block W); bolide flux | Digitised from Speyerer et al. 2016, Nature 538, 215, Fig. 2; Brown et al. 2002, Nature 420, 294 | `17f71b1061be514d` |
| `data/validation/lpi_live_oracle.json` | 405 reference cases of the LPI Lunar Impact Craters calculator | https://www.lpi.usra.edu/lunar/tools/lunarcratercalc/ (v1.4, 10/07), instrumented copy of `fresult()`, retrieved 2026-10-11 | `456797a56a3b0a0f` |
| `data/validation/collapse_development_hydrocode.json` | 33 lunar hydrocode craters with known impactors: Li & Yue (2026) author-selected parameter groups (25 SALEc-2D runs) and Rajšić et al. (2024) Table S5 lunar series (8 iSALE runs). **Development** data for the release-2.2 collapse exponent; earlier the held-out data of the test that rejected the release-2.1 prior | Li & Yue (2026), JGR Planets, doi:10.1029/2025JE009537; values from `data_viewer.html` of Zenodo 10.5281/zenodo.21977944 (CC-BY 4.0), retrieved 2026-11-12. Rajšić, Johnson, Collins & Hay (2024), JGR Planets 129, e2024JE008562, Supporting Information Table S5 (Europe PMC supplementary files, PMC11645987) | `82d1f5bc877348f3` |
| `data/validation/silber2017_isale_lunar.json` | 32 lunar iSALE-2D craters, 10–26 km. **Held out** for the collapse model (set aside before any of its constants were chosen); used for the release-2.1 and release-2.2 checks | Silber, Osinski, Johnson & Grieve (2017), JGR Planets 122, doi:10.1002/2016JE005236, Table 2 | `35265c6a595152f7` |
| `data/lab/holsapple_impacts_v1.3.csv` | Laboratory crater compilation (Block L; dry-sand law recovery and held-out granular transfer) | K. A. Holsapple, crater scaling database v1.3. The original host no longer responds; the public copy survives on the Internet Archive | `4c03f40e127048f3` |

**Known data defects** (documented, not corrected in the files):
- `holsapple_impacts_v1.3.csv`: 27 rows ("Pkastani Sandstone") are column-shifted, and code that reads the file excludes them. The 7 "White Sands Missile Impacts" rows misstate Moore (1976, USGS Professional Paper 812-B): the impacts were oblique; most targets are gypsum or colluvium, not alluvium; and the masses are not in the source. These rows are not used by any test.
- The LCROSS crater size is disputed in the literature (20 m to 30 m). The file uses the only direct image, 22 m (Fassett et al. 2024).

## External: not redistributed, needed only to rebuild derived files

Download these into the paths shown. The checksums are those recorded in `data/lunar/lunar_context_meta.json`.

| Dataset | Needed for | Path | Source | SHA-256 |
|---|---|---|---|---|
| LROC global mare boundaries (Nelson et al. 2014, LPSC 45, #2861) | Rebuilding the lunar context grid | `data/lunar/raw/LROC_GLOBAL_MARE_180.ZIP` | https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/EXTRAS/SHAPEFILE/LROC_GLOBAL_MARE/LROC_GLOBAL_MARE_180.ZIP | `a85073f6fe05a0b9…` |
| Jones & Rajšić (2026), lunar-surface-regolith v2.0.0 (doi:10.5281/zenodo.18829373), accompanying Rajšić et al. (2026, PSJ 7, 166); only `reproduce/data/RegolithData_Literature.xlsx` is used | Rebuilding the lunar context grid | `data/lunar/raw/rajsic_regolith_v2.0.0.zip` | https://github.com/mattjsquared/lunar-surface-regolith/archive/refs/tags/v2.0.0.zip | `bb9f6d985404c971…` |
| Robbins (2019) global lunar crater database, as an `.xlsx` export | Two optional checks in the development test suite (crater elongation and secondary-crater catalogue flags); not needed to run the code | `Real_data/Full_Crater_Catalogue.xlsx` | Robbins, S. J. (2019), JGR Planets 124, 871–892 (supplementary database) | - |

To rebuild the grid:

```bash
.venv/bin/python -m pip install -e ".[data]"
```

```bash
.venv/bin/python scripts/build_lunar_context.py
```
