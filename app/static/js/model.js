import { lineChart, stripPlot } from "./lib/charts.js?v=2.2.11";
import { fmtSI } from "./lib/format.js?v=2.2.11";
import { stackTables } from "./lib/tables.js?v=2.2.11";

const $ = (id) => document.getElementById(id);
// draw charts at the width they are shown at, so text keeps its real size
const chartWidth = (el) => { const cs = getComputedStyle(el); const w = el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight); return w > 200 ? Math.round(Math.min(w, 1100)) : 640; };
const pct = (x) => `${Math.round(100 * x)}%`;
// results are stored in log10 units (dex); each is shown with the equivalent factor or percentage
const factor = (x) => { const f = 10 ** x; return `&times;${f < 10 ? f.toFixed(2) : Math.round(f).toLocaleString("en-US")}`; };
const fac = (x) => `${x.toFixed(2)} dex<br><span class="sub-note">${factor(x)}</span>`;
const facIn = (x) => `${x.toFixed(2)} dex (${factor(x)})`;
const sgnDex = (x) => { const s = Math.abs(x).toFixed(2); return `${Number(s) === 0 ? "" : x > 0 ? "+" : "&minus;"}${s} dex`; };
const pctOf = (x) => { const d = 10 ** x - 1; const r = Math.round(Math.abs(100 * d)); return `${r === 0 ? "" : d > 0 ? "+" : "&minus;"}${r}%`; };
const offPct = (x) => `${sgnDex(x)} (${pctOf(x)})`;
const kg2 = (x) => Number(x.toPrecision(2)).toLocaleString("en-US");
const QNAME = { log10_mass_kg: "Impactor mass", log10_energy_j: "Impact energy", log10_velocity_m_s: "Impact speed",
  log10_momentum_kg_m_s: "Momentum", log10_diameter_m: "Impactor diameter" };
const PKG = { lpi2007: "LPI calculator (2007)", holsapple2003: "Holsapple theory (2003)", impacts2022: "Holsapple IMPACTS (2022)" };

function kv(el, rows) {
  el.innerHTML = rows.map(([k, v]) => `<div class="diag-item"><span class="k">${k}</span><span class="v">${v}</span></div>`).join("");
}
function addRow(tbody, cells) {
  const tr = document.createElement("tr");
  tr.innerHTML = cells.map((c, i) => `<td${i ? ' class="numeric"' : ""}>${c}</td>`).join("");
  tbody.appendChild(tr);
}

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

function pooledCoverage(C) {
  const keys = ["log10_mass_kg", "log10_energy_j", "log10_velocity_m_s"];
  const out = {};
  for (const k of keys) {
    let n = 0, c90 = 0, c68 = 0; const w = [];
    for (const r of C.results) {
      const q = r.per_quantity[k];
      n += r.n; c90 += q.coverage90 * r.n; c68 += q.coverage68 * r.n; w.push(q.median_width90_dex);
    }
    out[k] = { n, c90: c90 / n, c68: c68 / n, w: w.reduce((a, b) => a + b, 0) / w.length };
  }
  return out;
}

function render(bm, cmp) {
  const B = bm.blocks;
  const pc = pooledCoverage(B.C);
  const A1 = cmp.A_synthetic && cmp.A_synthetic.A1_original_world;
  const RT = cmp.runtime;
  const perCrater = RT ? RT.v2_median_s : null;
  const perCraterOld = RT ? RT.original_median_s : null;
  kv($("sum-method"), [
    ["How it is computed", "Directly from the model, no neural network"],
    ["Scaling constants", "Three published sets, compared"],
    ["Typical time per crater", perCrater ? `${perCrater.toFixed(2)} s (previous version: ${perCraterOld.toFixed(2)} s)` : "n/a"],
  ]);
  kv($("sum-cal"), [
    ["True mass inside the 90% range", pct(pc.log10_mass_kg.c90)],
    ["True energy inside the 90% range", pct(pc.log10_energy_j.c90)],
    ["True speed inside the 90% range", pct(pc.log10_velocity_m_s.c90)],
    ["Test craters", pc.log10_mass_kg.n.toLocaleString("en-US")],
  ]);
  const P = B.P.summary; const W = B.W.packages.lpi2007; const L = B.L.recovered;
  kv($("sum-real"), [
    ["Spacecraft craters inside the predicted range", P.forward_inside_90_AB.replace("/", " of ")],
    ["Median diameter offset, spacecraft", offPct(P.forward_median_log10_residual_AB)],
    ["New craters 7 m and larger", `${W.predicted_total_ge7m_at_delta0_F1.toFixed(0)} predicted, ${W.observed_total_ge7m} seen`],
    ["Scaling exponent from laboratory sand", `${L.mu.toFixed(3)} (published: 0.41)`],
  ]);

  // calibration table
  const cr = $("cal-rows"); cr.replaceChildren();
  for (const [k, v] of Object.entries(pc)) addRow(cr, [QNAME[k], pct(v.c68), pct(v.c90), fac(v.w), v.n.toLocaleString("en-US")]);
  $("cal-summary").textContent = `Test craters from 5 m to 5 km, made with each of the three sets of scaling constants. With this many craters, each percentage can be off by chance by about ${Math.round(100 * Math.sqrt(0.09 / (pc.log10_mass_kg.n / 3)))} points.`;

  // measured impacts
  const C = cmp.C_real_impacts;
  const rr = $("real-rows"); rr.replaceChildren();
  const byId = Object.fromEntries(B.P.events.map((e) => [e.id, e]));
  for (const e of C.events) {
    const p = byId[e.id];
    const label = p ? p.label : e.id;
    const fm = (a) => a ? `${kg2(a[1])} kg<br><span class="sub-note">${kg2(a[0])} to ${kg2(a[2])} kg</span>` : "n/a";
    addRow(rr, [
      `${label}${e.quality === "C" ? '<br><span class="sub-note">mass from a less direct source</span>' : ""}`,
      `${e.observed_d_m.toFixed(1)} m`,
      `${e.v2_forward_median_m.toFixed(1)} m<br><span class="sub-note">${e.v2_forward_90_m[0].toFixed(0)} to ${e.v2_forward_90_m[1].toFixed(0)} m</span>`,
      `${e.known_mass_kg.toLocaleString("en-US")} kg`,
      fm(e.final_inverse_mass_q05_q50_q95_kg || e.v2_inverse_mass_q05_q50_q95_kg),
      fm(e.final_with_speed_and_angle_mass_q05_q50_q95_kg || e.v2_with_speed_and_angle_mass_q05_q50_q95_kg),
    ]);
  }
  const inv = C.inverse_mass_AB;
  const invD = inv.final_diameter_only || inv.v2_diameter_only;
  const invE = inv.final_with_speed_and_angle || inv.v2_with_speed_and_angle;
  $("real-err-d").innerHTML = facIn(invD.log10_mass_kg.mae);
  $("real-err-e").innerHTML = facIn(invE.log10_mass_kg.mae);
  const nAB = C.events.filter((e) => e.quality !== "C").length;
  $("real-summary").innerHTML = `The table shows the ${C.events.length} impacts used in the comparison with the previous version: ${nAB} well documented, plus Ranger 7, whose mass comes from a less direct source. Across all ${P.n_events_used} spacecraft impacts in the validation report, the predicted diameters have a median offset of ${offPct(P.forward_median_log10_residual_AB)}, and ${P.forward_inside_90_AB.replace("/", " of ")} fall inside the 90% range. From the crater alone the model assumes natural asteroid speeds (about 18 km/s), so for the ${nAB} well-documented impacts the mass is biased low by ${facIn(Math.abs(invD.log10_mass_kg.bias))} on average. Given the known speed and angle, the mean absolute mass error is ${facIn(invE.log10_mass_kg.mae)}. The diameters and masses in this table come from the earlier compilation used for that comparison; the validation report uses updated values ${(() => { const c = C.events.find((e) => e.id === "apollo13_sivb"), q = byId.apollo13_sivb; return c && q && Math.abs(c.observed_d_m - q.observed_d_m) > 0.05 ? ` (for example ${q.observed_d_m.toFixed(1)} m rather than ${c.observed_d_m.toFixed(1)} m for the Apollo 13 crater)` : ""; })()}.`;
  const AB = C.events.filter((e) => e.quality !== "C");
  stripPlot($("real-strip"), {
    groups: [
      { name: "previous physics", values: AB.map((e) => e.observed_d_m / e.original_forward_45deg_m) },
      { name: "current model", values: AB.map((e) => e.observed_d_m / e.v2_forward_median_m) },
    ],
    yTarget: 1, yLabel: "observed / predicted", width: chartWidth($("real-strip")), height: 260,
  });

  // comparison table
  const t = $("cmp-rows"); t.replaceChildren();
  const add = (name, prev, cur, keys) => {
    for (const k of keys) {
      if (!prev || !cur || !prev[k] || !cur[k]) continue;
      addRow(t, [name, QNAME[k], fac(prev[k].mae), fac(cur[k].mae), pct(prev[k].coverage90), pct(cur[k].coverage90),
        prev[k].interval_score90.toFixed(2), cur[k].interval_score90.toFixed(2)]);
    }
  };
  const A = cmp.A_synthetic || {};
  if (A.A1_original_world) add("Simulated, previous version's assumptions", A.A1_original_world.original_app_diameter_only, (A.A1_original_world.final_diameter_only || A.A1_original_world.v2_diameter_only), ["log10_mass_kg", "log10_energy_j", "log10_velocity_m_s"]);
  if (A.A1_original_world) add("Same, previous version also given depth and other shape data", A.A1_original_world.original_network_full_14_channel_context, (A.A1_original_world.final_diameter_only || A.A1_original_world.v2_diameter_only), ["log10_mass_kg", "log10_energy_j"]);
  if (A.A2_v2_world) add("Simulated, current version's assumptions", A.A2_v2_world.original_app_diameter_only, (A.A2_v2_world.final_diameter_only || A.A2_v2_world.v2_diameter_only), ["log10_mass_kg", "log10_energy_j", "log10_velocity_m_s"]);
  if (A.A3_both_misspecified) add("Simulated, assumptions wrong for both", A.A3_both_misspecified.original_app_diameter_only, (A.A3_both_misspecified.final_diameter_only || A.A3_both_misspecified.v2_diameter_only), ["log10_mass_kg", "log10_energy_j"]);
  add("Spacecraft craters, diameter only", C.inverse_mass_AB.original_app, invD, ["log10_mass_kg"]);
  const n1 = A.A1_original_world ? (A.A1_original_world.final_diameter_only || A.A1_original_world.v2_diameter_only).n : 0;
  $("cmp-summary").innerHTML = `Error is the mean absolute difference between the posterior median and the true value in log<sub>10</sub> units (dex), with the equivalent factor below it. Simulated sets have about ${n1} craters each; the spacecraft set has 5. Each version does best on simulated craters made with its own assumptions, so those rows show how the versions behave when the assumptions are right or wrong, not how accurate they are in nature. In the previous version's simulations, depth and the other shape data come from the same impactor, so they help by design; whether real crater depths carry this information has not been tested. On the spacecraft craters both versions assume natural speeds; the current version does worse there unless the known speed is entered.`;

  // population
  const bins = B.W.bins_m.map((b) => b[0]);
  const cum = (arr) => arr.map((_, i) => arr.slice(i).reduce((a, b) => a + b, 0));
  const series = [{ name: "observed", xs: bins, ys: cum(B.W.observed_counts) }];
  for (const [k, v] of Object.entries(B.W.packages)) series.push({ name: PKG[k] || k, xs: bins, ys: cum(v.predicted_counts_at_delta0_F1) });
  lineChart($("pop-chart"), { xs: bins, series, xLabel: "crater diameter (m)", yLabel: "new craters at least this large", logX: true, fmtX: (x) => x.toLocaleString("en-US"), width: chartWidth($("pop-chart")), height: 300 });
  const pr = $("pop-rows"); pr.replaceChildren();
  for (const [k, v] of Object.entries(B.W.packages)) {
    const d = v.delta_log10_D_posterior; const y = v.regolith_strength_log10_pa_posterior;
    addRow(pr, [PKG[k] || k, v.predicted_total_ge7m_at_delta0_F1.toLocaleString("en-US", { maximumFractionDigits: 1, minimumFractionDigits: 1 }), v.observed_total_ge7m.toLocaleString("en-US"),
      `${sgnDex(d.q05)} to ${sgnDex(d.q95)}<br><span class="sub-note">${pctOf(d.q05)} to ${pctOf(d.q95)} in diameter</span>`, `${fmtSI(10 ** y.q05, "Pa")} to ${fmtSI(10 ** y.q95, "Pa")}`]);
  }
  $("pop-summary").textContent = `The survey watched the equivalent of ${(B.W.exposure_km2_yr / 1e6).toFixed(2)} million km² for one year. The impact rate itself is uncertain by about a factor of four, and this is included. A size offset range that includes zero means the scaling law and the impact rate agree. Survey totals were read from the published figure.`;

  // laboratory
  const lab = $("lab-rows"); lab.replaceChildren();
  addRow(lab, ["Scaling exponent found from dry-sand impacts", `${L.mu.toFixed(3)} (90%: ${L.mu_90[0].toFixed(3)} to ${L.mu_90[1].toFixed(3)})`, "0.41 in the published constants"]);
  const g = B.L.gravity_trend_log10_D10G_over_D502G;
  addRow(lab, ["Gravity dependence predicted for an independent laboratory", `${g.predicted.toFixed(3)}`, `${g.observed.toFixed(3)} measured`]);
  const off = B.L.held_out.map((x) => x.log10_pred_over_obs);
  addRow(lab, ["Size offset for that laboratory's sand", `${sgnDex(Math.min(...off))} to ${sgnDex(Math.max(...off))}<br><span class="sub-note">${pctOf(Math.min(...off))} to ${pctOf(Math.max(...off))}</span>`, "depends on the sand"]);
  const BL = cmp.B_laboratory;
  if (BL) {
    addRow(lab, ["Mean absolute crater volume error, previous version", fac(BL.original_production_v1.mae), `${BL.n} sand impacts`]);
    for (const k of ["lpi2007", "holsapple2003", "impacts2022"]) addRow(lab, [`Mean absolute crater volume error, ${PKG[k]}`, fac(BL["v2_" + k].mae), `${BL.n} sand impacts`]);
  }

  // robustness
  const rb = $("rob-rows"); rb.replaceChildren();
  const RN = {
    "angle law q=1.3 (steeper than declared 0.5-1.0)": "Crater size depends more strongly on impact angle than assumed",
    "model-form residual 0.2 dex (declared 0.1)": "Real craters scatter twice as much about the scaling law as assumed",
    "30% secondaries, engine assumes primaries only": "30% of craters are secondaries, not declared",
    "30% secondaries, engine told P(secondary)=0.3": "30% of craters are secondaries, declared",
    "meteoroid population, engine assumes asteroidal": "Impactors are meteoroids, asteroids assumed",
  };
  for (const r of B.R.results) addRow(rb, [RN[r.label] || r.label, pct(r.per_quantity.log10_mass_kg.coverage90), pct(r.per_quantity.log10_velocity_m_s.coverage90)]);

  // location
  const T = B.T.cross_validation;
  $("loc-text").textContent = `Coordinates tell whether the crater lies on mare basalt or highland crust, and the model uses this. They do not tell how thick the loose surface layer is at that spot: across ${T.n_points} published measurements, a map filled in between measured sites predicted the thickness worse (root-mean-square error in ln thickness ${T.rmse_ln_idw.toFixed(2)}, about ${Math.round(100 * (Math.exp(T.rmse_ln_idw) - 1))}%) than a single average (${T.rmse_ln_global_mean.toFixed(2)}, about ${Math.round(100 * (Math.exp(T.rmse_ln_global_mean) - 1))}%). The model therefore uses average thicknesses for mare and highland ground.`;
  stackTables(document);
}

Promise.all([getJSON("/api/v2/benchmarks"), getJSON("/api/v2/comparison").catch(() => ({}))])
  .then(([bm, cmp]) => render(bm, cmp))
  .catch((e) => { $("err").textContent = `Could not load validation results: ${e.message}`; $("err").hidden = false; });

// plain-language versions of the research findings; the numbers are those of the stored results
const FINDING_TEXT = {
  "compact-inverse": ["Re-measuring spacecraft craters from images does not make mass estimates more accurate.", "With speed and angle known, the mean absolute mass error was 0.126 dex (&times;1.34) with published diameters and 0.141 dex (&times;1.38) with re-measured ones (11 craters)."],
  "diameter-precision": ["Measuring the diameter more precisely than about 5% barely narrows the mass range.", "For a 10 m crater the 90% mass range spans 1.64 dex (&times;44) at 0.02 dex diameter error, 1.63 dex at 0.005 dex and 1.97 dex (&times;93) at 0.10 dex."],
  "domain-transfer": ["Real craters scatter about the scaling law by about 0.065 dex (16%), and learning this from data did not beat the 0.10 dex (26%) the model assumes.", "Nine independent test sets (laboratory sands, the Ryugu crater, four spacecraft families): between-set standard deviation 0.065 dex. Learning the scatter did not predict the left-out sets better than the fixed 0.10 dex (log score 9.96 against 10.26); 7 of 9 inside their 90% ranges."],
  "scatter-model": ["Automatic detection of new craters by comparing before and after images does not work.", "On 40 known new craters the detectors reached an AUROC of 0.54 and 0.59, where 0.50 is chance and 0.75 was the threshold set in advance."],
  "secondary-classifier": ["Elongation and shallow depth pick out secondary craters near Kepler.", "610 craters near Kepler, tested on spatially held-out areas: AUROC 0.944, accuracy 90% (87% from depth/diameter alone). One region only."],
  "secondary-prior": ["In simulations, using the shape-based chance of a secondary crater corrects the mass estimate.", "120 craters: mean absolute mass error 1.54 dex (&times;35) when all are assumed primary, 0.66 dex (&times;4.6) with the classifier weight; 90% coverage 45% against 93%."],
  "region-transfer": ["The secondary-crater test does not carry over to another region.", "6,149 craters of 1 to 1.5 km in the Copernicus secondary field (Singer et al. 2020): AUROC 0.39 (90%: 0.36 to 0.42), below chance. Secondaries there are deeper than the craters around them (depth/diameter 0.112 against 0.084), the opposite of Kepler."],
  "regolith-context": ["Crater shape plus the craters around it picks out secondaries in regions not used for training.", "1,842 independently labelled craters in 6 held-out regions: AUROC 0.84 (0.82 to 0.85), against 0.72 from shape alone. In simulations (160 cases) the mean absolute mass error fell from 1.30 dex to 0.94 dex with the surroundings and 0.97 dex with shape only."],
  "crater-age": ["Removing likely secondary craters does not bring crater-count ages closer to the ages of returned rock samples.", "7 sample-return count areas, mean absolute log<sub>10</sub> age ratio: 0.041 with nothing removed, 0.063 using shape, 0.043 using shape and surroundings, 0.039 using the catalogue flag."],
  "flash-leave-one-out": ["Impact flashes predict the size of the crater they made, when the share of energy turned into light is taken from the other cases.", "3 flash and crater pairs, each left out in turn: all 3 inside the 90% range, mean absolute log<sub>10</sub> diameter error 0.115 dex (&times;1.30), or 0.165 dex with the default efficiency prior."],
  "flash-efficiency-subsets": ["The published share of impact energy turned into light, 0.6% (Sheward et al. 2025), rests mainly on two craters smaller than 5 m and on the choice of scaling law.", "Repeating their procedure with their plotted Holsapple law: luminous efficiency 2.2 &times; 10<sup>&minus;3</sup> with all six craters, 5.6 &times; 10<sup>&minus;4</sup> without the two below 5 m, 6.4 &times; 10<sup>&minus;4</sup> with the three in-range pairs."],
  "flash-efficiency-population": ["Impact rates suggest a share of energy turned into light about ten times higher than the three flash and crater pairs do.", "From flash rates, the bolide flux and new-crater counts: 6.1 &times; 10<sup>&minus;3</sup> (90%: 1.5 &times; 10<sup>&minus;3</sup> to 2.5 &times; 10<sup>&minus;2</sup>). With this value only 1 of the 3 pairs falls inside its 90% range, with a mean log<sub>10</sub> diameter error of &minus;0.33 dex."],
  "mass-prior": ["A flat log-mass prior overestimates natural impactor masses, so each impactor type now has its own mass prior.", "120 simulated natural craters drawn from the Brown et al. (2002) size distribution: mass bias +0.48 dex (&times;3.0) and 75% coverage with the flat prior; &minus;0.003 dex and 91% with the population prior. Spacecraft keep the flat prior."],
};
const STATUS_TEXT = {
  "compact-inverse": "Established", "diameter-precision": "Established (in the model)", "domain-transfer": "Established",
  "scatter-model": "Negative result", "secondary-classifier": "Preliminary", "secondary-prior": "Simulation only; overtaken by the next test",
  "region-transfer": "Negative result (test set in advance)", "regolith-context": "Works for classing craters; not used in the estimate",
  "crater-age": "Negative result (test set in advance)", "flash-leave-one-out": "Consistent, but only 3 cases",
  "flash-efficiency-subsets": "Established as far as the paper allows", "flash-efficiency-population": "Unresolved; default unchanged",
  "mass-prior": "Adopted as the default (test set in advance)",
};
const EVIDENCE_TEXT = (e) => (/simulated/i.test(e) && /real/i.test(e) ? "Real and simulated data" : /simulated/i.test(e) ? "Simulation" : /laboratory/i.test(e) ? "Real and laboratory data" : "Real data");

getJSON("/api/v2/findings")
  .then((F) => {
    const tb = $("find-rows"); tb.replaceChildren();
    for (const f of F.findings) {
      const [finding, result] = FINDING_TEXT[f.id] || [f.finding, f.result];
      const tr = document.createElement("tr");
      [finding, EVIDENCE_TEXT(f.evidence), result, STATUS_TEXT[f.id] || f.status].forEach((c, i) => {
        const td = document.createElement("td");
        if (i === 2 && FINDING_TEXT[f.id]) td.innerHTML = c; else td.textContent = c;
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    }
    stackTables(document);
  })
  .catch(() => { $("find-rows").closest("section").hidden = true; });
