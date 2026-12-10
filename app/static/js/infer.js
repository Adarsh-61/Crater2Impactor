import { fmtSI, median, fmtEnergyTNT, fmtSciHTML } from "./lib/format.js?v=2.2.11";
import { histogram, scatter, profileChart } from "./lib/charts.js?v=2.2.11";
import { stackTables } from "./lib/tables.js?v=2.2.11";

const $ = (id) => document.getElementById(id);

// Display order and labels follow the original table; keys are the inference quantities.
const PARAMS = [
  ["log10_diameter_m", "logDp", "Impactor diameter"],
  ["log10_velocity_m_s", "logU", "Impact speed"],
  ["log10_density_kg_m3", "logDelta", "Impactor density"],
  ["log10_strength_pa", "logY", "Ground strength"],
  ["log10_target_density_kg_m3", "logRhoT", "Ground density"],
  ["angle_from_vertical_deg", null, "Impact angle from vertical"],
];
const DERIVED = [
  ["log10_mass_kg", "logM", "Impactor mass"],
  ["log10_energy_j", "logE", "Impact energy"],
  ["log10_momentum_kg_m_s", null, "Momentum"],
];
const AXIS = {
  log10_diameter_m: "log₁₀ impactor diameter (m)",
  log10_velocity_m_s: "log₁₀ impact speed (m/s)",
  log10_density_kg_m3: "log₁₀ impactor density (kg/m³)",
  log10_strength_pa: "log₁₀ ground strength (Pa)",
  log10_target_density_kg_m3: "log₁₀ ground density (kg/m³)",
  log10_mass_kg: "log₁₀ impactor mass (kg)",
  log10_energy_j: "log₁₀ impact energy (J)",
};
const SHORT = {
  log10_diameter_m: "size", log10_velocity_m_s: "speed", log10_density_kg_m3: "impactor density",
  log10_strength_pa: "ground strength", log10_target_density_kg_m3: "ground density",
};
const STATUS = {
  well_constrained: ["Well known", "data-informed"],
  constrained: ["Set by the crater", "data-informed"],
  assumption_dependent: ["Depends on assumptions", "assumed"],
  weakly_constrained: ["Slightly narrowed", "assumed"],
  prior_dominated: ["Assumed, not measured", "prior-only"],
  unreliable: ["Not reliable", "unreliable"],
};
// fresh simple-crater depth/diameter range; replaced by the engine's value from /api/v2/options
let FRESH_DD = [0.11, 0.17];
const ONSET_LO_M = 10600;
const CLASS_NAME = { regolith: "Loose surface layer", fractured_rock: "Broken highland crust", competent_rock: "Solid mare basalt" };
const PKG_NAME = { lpi2007: "LPI calculator (2007)", holsapple2003: "Holsapple theory (2003)", impacts2022: "Holsapple IMPACTS (2022)" };
const POP_NAME = { asteroidal: "Asteroid", meteoroid: "Meteoroid", secondary: "Secondary", artificial: "Spacecraft" };
const BUDGET_NAME = {
  velocity: "Impact speed", impactor_density: "Impactor density", impact_angle: "Impact angle",
  target_density: "Ground density", target_strength: "Ground strength", angle_law_q: "Angle effect on crater size",
  target_class: "Type of ground", scaling_package: "Scaling constants", impactor_population: "Impactor type",
  "crater_size (measurement + model form)": "Diameter measurement and scatter of real craters",
  "non-linear / interaction": "Combined effects",
};

// one depth check for the preview and the result, with the engine's fresh-crater range
function depthCheck(rim, depth, floorD, peakH) {
  if (!(rim > 0) || depth === null) return "Depth not entered";
  if (depth >= rim) return "Depth is not smaller than the diameter; check it";
  if (rim >= ONSET_LO_M || (peakH || 0) > 0 || (floorD || 0) > 0) return "Not checked for complex craters";
  const dd = depth / rim;
  if (dd > 0.3) return "Deeper than fresh craters; check the value";
  if (dd > FRESH_DD[1]) return `Deeper than typical fresh craters (${FRESH_DD[0]} to ${FRESH_DD[1]})`;
  if (dd >= FRESH_DD[0]) return "Within the fresh-crater range";
  return "Shallower than fresh craters: worn or partly filled";
}

// the engine's notes, rewritten in plain sentences that keep its numbers; anything unmatched is shown as it is
const dexX = (d) => `${d} dex (&times;${(10 ** parseFloat(d)).toFixed(2)})`;
const NOTE_RULES = [
  [/^RESULT NOT RELIABLE/, () => null],
  [/^Complex crater \(posterior probability (\d+)%\): the collapse step \(eta ([\d.]+)-([\d.]+)/, (m, j) =>
    `${(j.input.rim_diameter_m || 0) >= 3e5 ? "Basin, formed through collapse" : "Complex crater"} (posterior probability ${m[1]}%). The rim was traced back through the collapse step, with the exponent &eta; between ${m[2]} and ${m[3]} and an onset between 10.6 and 17 km. This step is calibrated on three sets of lunar hydrocode simulations, not on craters with known impactors (none exists above about 1 km). No independent test exists above about 26 km, and the simulation sets differ by up to 0.15 in &eta;, about ${dexX("0.1")} in impactor diameter at 100 km.`],
  [/^(\d+)% of the posterior has impactor diameters outside ([\d.]+)-([\d.]+) km/, (m) =>
    `${m[1]}% of the posterior has impactor diameters outside ${m[2]} to ${m[3]} km, the range of the simulations behind the thinned-crust relation (Miljkovi&cacute; et al. 2016), so the relation is extrapolated there.`],
  [/^Basin observable used/, () =>
    "The thinned-crust diameter is linked to the impactor through vertical-impact hydrocode simulations (iSALE-2D) for three crustal thermal profiles (Miljkovi&cacute; et al. 2016). This is where the thermal state of the young Moon enters the estimate. The simulations have no published scatter, so 0.05 dex (&times;1.12) is assumed, and the relation has not been tested on lunar basins with known impactors."],
  [/^(\d+)% of the asteroidal posterior has impactor diameters outside 1 m-30 km/, (m) =>
    `${m[1]}% of the asteroidal posterior has impactor diameters outside 1 m to 30 km, the range of the NEOMOD3 near-Earth asteroid size distribution, so its end slopes are extrapolated.`],
  [/^Basin-scale crater/, (m, j) =>
    `Basin-scale crater. The rim route through the collapse step does not model the thermal state of the Moon at the time of impact, which can change basin size by up to about 2&times; for the same impactor, nor ancient impactor populations, and the topographic rim is a poor record of a basin. ${given(j, "crustal_thinning_diameter_km") ? "The thermal state enters only through the thinned-crust measurement above." : "Entering the thinned-crust diameter adds a model that includes the thermal state."}`],
  [/^Crater below 1 m/, () => "Crater below 1 m, smaller than any observed new lunar crater."],
  [/^Crater below 5 m/, () => "Crater below 5 m, smaller than any crater in the simulated or measured tests. The strength of the near-surface regolith dominates here and is poorly known."],
  [/^(\d+)% prior probability that this crater formed in a layered/, (m) =>
    `${m[1]}% prior probability that the crater formed in regolith over rock (rim diameter 4 to 20 times the regolith thickness), where no tested crater scaling exists; the two cases are treated as a mixture.`],
  [/^Secondary-impact scenario/, () => "Secondary-crater scenario: speeds below about 1 km/s are outside the tested range of crater scaling (LPI 2007; IMPACTS 2022)."],
  [/^Artificial-impactor scenario.*?mean mass error of ([\d.]+) dex/, (m) =>
    `Spacecraft scenario: hollow, elongated vehicles at 1.6 to 2.9 km/s are outside the conditions crater scaling was built for, and the density used is the bulk density of the vehicle. On five spacecraft craters this mode gave a mean mass error of ${dexX(m[1])} from the diameter alone; those craters were used while building the model, so this is not an independent test.`],
  [/ejecta pattern is provisional/, () => "The impact angle from the ejecta pattern is provisional. In its one independent check (the 17 March 2013 flash crater, with the angle known from fireball orbits) the true angle lay about 5&deg; outside the 90% credible range."],
  [/ejecta-pattern thresholds describe/, () => "The ejecta-pattern thresholds describe compact natural impactors; hollow vehicles can make asymmetric or elongated craters at steep angles."],
  [/^Flash energy given as '([^']+)': converted .*? factor of ([\d.e+-]+) to ([\d.e+-]+)\./, (m) =>
    `Flash energy given as "${m[1]}"; it was converted to the whole-flash energy in the 0.5 &micro;m band with a factor of ${m[2]} to ${m[3]}.`],
  [/^(\d+)% of posterior draws are glancing/, (m) => `${m[1]}% of the posterior draws are glancing impacts (more than 75&deg; from vertical), where crater scaling does not apply.`],
  [/^The flash energy and the crater are hard to reconcile \(predictive p = ([\d.]+)\): from the crater alone, a luminous energy of ([\d.e+-]+) to ([\d.e+-]+) J/, (m) =>
    `The flash energy and the crater are hard to reconcile (predictive p = ${m[1]}): from the crater alone, a light energy of ${m[2]} to ${m[3]} J is expected (90%). The luminous efficiency, the speed or the scaling may not apply to this event.`],
  [/^The measured (.+?) is hard to reconcile .*?\(predictive p = ([^;]+); from the crater alone, (.+?) is expected, 90%\)/, (m) =>
    `The measured ${m[1]} is hard to reconcile with the crater and the chosen impactor types (predictive p = ${m[2]}); from the crater alone, ${m[3]} is expected (90%).`],
  [/^Low effective sample size \((\d+)\)/, (m) => `Low effective sample size (${m[1]}) in at least one scenario, so the ranges may shift slightly between runs.`],
  [/^Secondary-crater probability from depth\/diameter and ellipticity: (\d+)%/, (m) =>
    `Secondary-crater probability from depth/diameter and elongation: ${m[1]}%, used as the weight of the secondary scenario. The classifier was trained near Kepler only and did not transfer to the Copernicus secondary field (AUROC 0.39), so use it only for similar settings.`],
  [/^Secondary probability extrapolates beyond its training craters \((.+)\)/, (m) => `The secondary-crater probability extrapolates beyond its training craters (${m[1]}); treat it as indicative.`],
  [/^Spacecraft calibration/, () => "Spacecraft calibration: the crater scatter was learned from 11 lunar spacecraft craters (2.4 to 2.7 km/s) and does not apply to natural impactors."],
  [/^Only one of latitude/, () => "Only one coordinate was entered, so the location was not used."],
];
function given(j, k) {
  const ev = j.input.event || {};
  return ev[k] !== null && ev[k] !== undefined;
}
// fixed-point number with a true minus sign
function signed(v, digits) {
  const s = Math.abs(v).toFixed(digits);
  return v < 0 && Number(s) !== 0 ? `\u2212${s}` : s;
}
function plainNotes(flags, j) {
  const out = [];
  for (const f of flags || []) {
    const rule = NOTE_RULES.find(([re]) => re.test(f));
    const text = rule ? rule[1](f.match(rule[0]), j) : f.replace(/[<>&]/g, (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;" }[c]));
    if (text && !out.includes(text)) out.push(text);
  }
  return out;
}
function plainReasons(reasons) {
  return (reasons || []).map((r) => {
    let m;
    if (/1000 km/.test(r)) return "The crater is larger than about 1000 km, where crater scaling breaks down (curvature of the Moon, giant oblique impacts; Miljkovi&cacute; et al. 2021) and no tested relation exists.";
    if ((m = r.match(/effective sample size ([\d.]+)/))) return `The effective sample size is only ${m[1]}: the measurements are nearly incompatible with the chosen assumptions and scaling.`;
    if ((m = r.match(/^([\d.]+%) of the posterior lies at the numerical mass bound/))) return `${m[1]} of the posterior lies at the edge of the allowed mass range: the crater measurement is too uncertain to constrain the mass.`;
    if ((m = r.match(/flash energy incompatible with the crater \(predictive p = ([^)]+)\)/))) return `The flash energy is incompatible with the crater (predictive p = ${m[1]}).`;
    if ((m = r.match(/measured (.+?) incompatible .*\(predictive p = ([^)]+)\)/))) return `The measured ${m[1]} is incompatible with the crater and the chosen impactor types (predictive p = ${m[2]}).`;
    return r;
  }).join(" ");
}

function setErr(id, msg) {
  const box = $(id);
  if (!box) return;
  if (!msg) { box.hidden = true; box.textContent = ""; return; }
  box.hidden = false; box.textContent = msg;
}

// field names in the API's validation messages, as labelled on the page
const API_FIELD = {
  rim_diameter_m: "Rim diameter", sigma_meas_dex: "Measurement uncertainty", latitude_deg: "Latitude", longitude_deg: "Longitude",
  depth_m: "Depth", rim_height_m: "Rim height", central_peak_height_m: "Central peak height", floor_diameter_m: "Floor diameter",
  ejecta_radius_m: "Ejecta reach", melt_volume_m3: "Melt volume", ellipticity: "Elongation", sigma_mf_dex: "Scatter of real craters",
  velocity_km_s: "Speed", velocity_sigma_rel: "Speed uncertainty", mass_kg: "Impactor mass", mass_sigma_dex: "Mass uncertainty",
  impactor_density_kg_m3: "Impactor density", angle_from_vertical_deg: "Angle from vertical", elevation_sigma_deg: "Angle uncertainty",
  flash_energy_j: "Flash light energy", flash_sigma_dex: "Flash uncertainty", crustal_thinning_diameter_km: "Thinned-crust diameter",
  crustal_thinning_sigma_rel: "Thinned-crust uncertainty", angle_q_min: "Angle effect (from)", angle_q_max: "Angle effect (to)",
};
async function fetchJSON(url, opts) {
  let res;
  try { res = await fetch(url, opts); } catch {
    throw new Error("the server could not be reached. Check the connection and try again.");
  }
  if (!res.ok) {
    let detail = res.status >= 500 ? "the server had an internal error. Please try again, and report it if it persists." : res.statusText;
    try {
      const data = await res.json();
      if (Array.isArray(data.detail)) detail = data.detail.map((e) => `${API_FIELD[(e.loc || []).slice(-1)[0]] || (e.loc || []).slice(-1)[0] || "Input"}: ${(e.msg || "").replace(/^Input should be/, "should be")}`).join("; ");
      else if (data.detail) detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
    }
    throw new Error(`HTTP ${res.status}: ${detail}`);
  }
  return res.json();
}

function value(id) {
  const el = $(id);
  if (!el || typeof el.value !== "string") return null;
  const raw = el.value.trim();
  if (!raw) return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function sig3(x) {
  return x >= 0.01 && x < 1e4 ? Number(x.toPrecision(3)).toLocaleString("en-US") : fmtSciHTML(x, 2);
}

const nw = (s) => `<span class="nw">${s}</span>`;

function fmtQ(key, v) {
  return nw(fmtQraw(key, v));
}

function fmtQraw(key, v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "n/a";
  if (key === "angle_from_vertical_deg") return `${v.toFixed(0)}°`;
  const x = 10 ** v;
  if (key === "log10_velocity_m_s") return `${(x / 1000).toPrecision(3)} km/s`;
  if (key === "log10_density_kg_m3" || key === "log10_target_density_kg_m3") return `${(x / 1000).toFixed(2)} g/cm³`;
  if (key === "log10_strength_pa") return fmtSI(x, "Pa");
  if (key === "log10_diameter_m") {
    if (x >= 1000) return `${Number((x / 1000).toPrecision(3))} km`;
    if (x >= 0.01) return `${Number(x.toPrecision(3))} m`;
    return `${sig3(x)} m`;
  }
  if (key === "log10_mass_kg") return `${sig3(x)} kg`;
  if (key === "log10_energy_j") return `${sig3(x)} J`;
  if (key === "log10_momentum_kg_m_s") return `${sig3(x)} kg m/s`;
  return String(x);
}

// ---------------------------------------------------------------- live input preview (original)
function measurementGeometry() {
  const rim = value("rim"); const depth = value("depth"); const height = value("rh");
  const peakH = value("peak-h"); const floorD = value("floor-d");
  const geo = $("geo-setting") ? $("geo-setting").value : "unconstrained";
  const lat = value("lat"); const lon = value("lon");
  const slot = $("input-profile"); const note = $("input-profile-note");
  if (!slot || !note) return;
  if (!(rim > 0)) {
    slot.innerHTML = `<svg viewBox="0 0 760 275" style="width: 100%; height: auto;" role="img" aria-label="Empty crater geometry guide"><rect width="760" height="275" fill="transparent"/><line x1="20" y1="110" x2="740" y2="110" stroke="#c3d0d2" stroke-width="1" stroke-dasharray="4 4"/><path d="M170 100 C205 125 300 200 380 200 C460 200 555 125 590 100" fill="none" stroke="#8ba1a7" stroke-width="2" stroke-dasharray="5 6"/><text x="380" y="150" fill="#5a686e" text-anchor="middle" font-family="Instrument Sans, sans-serif" font-size="13">enter rim diameter to preview the crater profile</text></svg>`;
    note.textContent = "Enter rim diameter to construct the profile preview.";
    $("live-ratio").textContent = "-";
    $("live-regime").textContent = "Enter a diameter";
    $("live-geo").textContent = "Unknown";
    $("live-status").textContent = "Depth not entered";
    return;
  }
  const isComplex = rim >= ONSET_LO_M || (peakH !== null && peakH > 0) || (floorD !== null && floorD > 0);
  const dNom = isComplex ? (0.2 * 16000 * Math.pow(rim / 16000, 0.301)) : (rim * 0.209);
  const dVal = depth !== null ? depth : dNom;
  const hNom = rim * (isComplex ? 0.025 : 0.036);
  const hVal = height !== null ? height : hNom;
  const ratio = dVal / Math.max(rim, 1);

  const w = 760; const hSvg = 275; const yDatum = 110;
  const xRimL = 170; const xRimR = 590; const xMid = 380; const cavityW = 420;
  const xEjectaL = 85; const xEjectaR = 675;
  const hRel = hVal / Math.max(dVal, 1);
  const rimPx = Math.max(12, Math.min(26, Math.round(hRel * 80 + 10)));
  const yCrest = yDatum - rimPx;
  const depthPx = Math.max(65, Math.min(100, Math.round(ratio * 240 + 45)));
  const yFloor = yDatum + depthPx;

  let pathD = "";
  let peakMarkup = "";
  let xDimD = xMid - 80;
  if (isComplex) {
    const fRatio = Math.min(0.55, Math.max(0.22, (floorD || (rim * 0.40)) / rim));
    const floorHalfW = (cavityW / 2) * fRatio;
    const xFL = xMid - floorHalfW;
    const xFR = xMid + floorHalfW;
    const hasPeak = (peakH !== null && peakH > 0);
    const pkVal = hasPeak ? peakH : 0;
    const pkRatio = Math.min(0.68, Math.max(0.20, pkVal / Math.max(dVal, 1)));
    const pkPx = Math.round(depthPx * pkRatio);
    const yPeak = yFloor - pkPx;
    const pkHalfW = Math.min(32, Math.max(16, floorHalfW * 0.42));
    if (hasPeak && pkVal > 0) {
      pathD = `M ${xEjectaL} ${yDatum} C ${xEjectaL + 40} ${yDatum}, ${xRimL - 25} ${yCrest}, ${xRimL} ${yCrest} C ${xRimL + 25} ${yCrest + 10}, ${xFL - 28} ${yFloor - 5}, ${xFL} ${yFloor} L ${xMid - pkHalfW} ${yFloor} C ${xMid - pkHalfW * 0.5} ${yFloor}, ${xMid - 8} ${yPeak}, ${xMid} ${yPeak} C ${xMid + 8} ${yPeak}, ${xMid + pkHalfW * 0.5} ${yFloor}, ${xMid + pkHalfW} ${yFloor} L ${xFR} ${yFloor} C ${xFR + 28} ${yFloor - 5}, ${xRimR - 25} ${yCrest + 10}, ${xRimR} ${yCrest} C ${xRimR + 25} ${yCrest}, ${xEjectaR - 40} ${yDatum}, ${xEjectaR} ${yDatum}`;
      peakMarkup = `<line x1="${xMid}" y1="${yFloor}" x2="${xMid}" y2="${yPeak}" stroke="#0e4b68" stroke-width="1.1" stroke-dasharray="2 2"/><circle cx="${xMid}" cy="${yPeak}" r="2.5" fill="#0e4b68"/><rect x="${xMid - 45}" y="${yPeak - 20}" width="90" height="16" rx="3" fill="#ffffff" opacity="0.9" stroke="#c9d8dc" stroke-width="0.8"/><text x="${xMid}" y="${yPeak - 8}" fill="#0e4b68" text-anchor="middle" font-family="Instrument Sans, sans-serif" font-size="11" font-weight="600">peak ${fmtSI(pkVal, "m")}</text>`;
    } else {
      pathD = `M ${xEjectaL} ${yDatum} C ${xEjectaL + 40} ${yDatum}, ${xRimL - 25} ${yCrest}, ${xRimL} ${yCrest} C ${xRimL + 25} ${yCrest + 10}, ${xFL - 28} ${yFloor - 5}, ${xFL} ${yFloor} L ${xFR} ${yFloor} C ${xFR + 28} ${yFloor - 5}, ${xRimR - 25} ${yCrest + 10}, ${xRimR} ${yCrest} C ${xRimR + 25} ${yCrest}, ${xEjectaR - 40} ${yDatum}, ${xEjectaR} ${yDatum}`;
    }
    xDimD = Math.max(xRimL + 50, (xRimL + xFL) / 2);
  } else {
    pathD = `M ${xEjectaL} ${yDatum} C ${xEjectaL + 40} ${yDatum}, ${xRimL - 25} ${yCrest}, ${xRimL} ${yCrest} C ${xRimL + 35} ${yCrest + 20}, ${xMid - 80} ${yFloor}, ${xMid} ${yFloor} C ${xMid + 80} ${yFloor}, ${xRimR - 35} ${yCrest + 20}, ${xRimR} ${yCrest} C ${xRimR + 25} ${yCrest}, ${xEjectaR - 40} ${yDatum}, ${xEjectaR} ${yDatum}`;
  }
  const bedrockPoly = `${pathD} L ${xEjectaR} 242 L ${xEjectaL} 242 Z`;
  const depthStr = depth !== null ? fmtSI(depth, "m") : fmtSI(dVal, "m") + " (nominal)";
  const heightStr = height !== null ? fmtSI(height, "m") : fmtSI(hVal, "m") + " (nominal)";
  const rimStr = fmtSI(rim, "m");
  // same classes as the "Crater type" line below the preview (regimeLabel), in sentence case like the rest of the page
  const regimeTitle = rim >= 3e5 ? "Basin" : rim >= 17000 ? "Complex crater" : rim >= ONSET_LO_M ? "Transitional crater"
    : isComplex ? "Crater with a floor or peak" : "Simple bowl";
  const dPillW = Math.max(120, Math.round(depthStr.length * 6.8 + 48));
  const hPillW = Math.max(130, Math.round(heightStr.length * 6.8 + 66));
  const rPillW = Math.max(150, Math.round(rimStr.length * 6.8 + 82));
  slot.innerHTML = `<svg viewBox="0 0 ${w} ${hSvg}" style="width: 100%; height: auto;" role="img" aria-label="Crater cross-section profile"><defs><marker id="arr-dim" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto"><path d="M 0 1.5 L 3.5 3 L 0 4.5 Z" fill="#1d5e7b"/></marker><marker id="arr-dim-rev" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto"><path d="M 3.5 1.5 L 0 3 L 3.5 4.5 Z" fill="#1d5e7b"/></marker><linearGradient id="crust-grad" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#eaf1f3" stop-opacity="0.6"/><stop offset="100%" stop-color="#f7fafb" stop-opacity="0.1"/></linearGradient></defs><path d="${bedrockPoly}" fill="url(#crust-grad)" stroke="none"/><line x1="20" y1="${yDatum}" x2="${w - 20}" y2="${yDatum}" stroke="#788c92" stroke-width="1" stroke-dasharray="4 4" opacity="0.85"/><text x="24" y="${yDatum - 6}" fill="#485a5f" font-family="Instrument Sans, sans-serif" font-size="10.5" font-weight="600">pre-impact surface</text><path d="${pathD}" fill="none" stroke="#1d5e7b" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/><circle cx="${xRimL}" cy="${yCrest}" r="2.8" fill="#1d5e7b"/><circle cx="${xRimR}" cy="${yCrest}" r="2.8" fill="#1d5e7b"/>${peakMarkup}<line x1="${xRimL}" y1="242" x2="${xRimR}" y2="242" stroke="#1d5e7b" stroke-width="1.1" marker-start="url(#arr-dim-rev)" marker-end="url(#arr-dim)"/><line x1="${xRimL}" y1="${yCrest + 6}" x2="${xRimL}" y2="249" stroke="#1d5e7b" stroke-width="0.8" stroke-dasharray="2 2" opacity="0.4"/><line x1="${xRimR}" y1="${yCrest + 6}" x2="${xRimR}" y2="249" stroke="#1d5e7b" stroke-width="0.8" stroke-dasharray="2 2" opacity="0.4"/><rect x="${xMid - rPillW / 2}" y="233" width="${rPillW}" height="18" rx="3" fill="#ffffff" opacity="0.95" stroke="#c9d8dc" stroke-width="0.8"/><text x="${xMid}" y="246" fill="#1d5e7b" text-anchor="middle" font-family="Instrument Sans, sans-serif" font-size="11.5" font-weight="600">rim diameter: ${rimStr}</text><line x1="${xDimD}" y1="${yCrest}" x2="${xDimD}" y2="${yFloor}" stroke="#1d5e7b" stroke-width="1.1" marker-start="url(#arr-dim-rev)" marker-end="url(#arr-dim)"/><line x1="${xDimD - 6}" y1="${yCrest}" x2="${xRimL}" y2="${yCrest}" stroke="#1d5e7b" stroke-width="0.8" stroke-dasharray="2 2" opacity="0.4"/><line x1="${xDimD - 6}" y1="${yFloor}" x2="${xMid}" y2="${yFloor}" stroke="#1d5e7b" stroke-width="0.8" stroke-dasharray="2 2" opacity="0.4"/><rect x="${xDimD - dPillW / 2}" y="${(yCrest + yFloor) / 2 - 9}" width="${dPillW}" height="18" rx="3" fill="#ffffff" opacity="0.95" stroke="#c9d8dc" stroke-width="0.8"/><text x="${xDimD}" y="${(yCrest + yFloor) / 2 + 4}" fill="#1d5e7b" text-anchor="middle" font-family="Instrument Sans, sans-serif" font-size="11" font-weight="600">depth: ${depthStr}</text><line x1="${xRimR}" y1="${yCrest}" x2="${xRimR}" y2="${yDatum}" stroke="#1d5e7b" stroke-width="1.1" stroke-dasharray="2 2"/><rect x="${xRimR - hPillW / 2}" y="${yCrest - 24}" width="${hPillW}" height="18" rx="3" fill="#ffffff" opacity="0.95" stroke="#c9d8dc" stroke-width="0.8"/><text x="${xRimR}" y="${yCrest - 11}" fill="#1d5e7b" text-anchor="middle" font-family="Instrument Sans, sans-serif" font-size="11" font-weight="600">rim height: ${heightStr}</text><text x="${xMid}" y="26" fill="#1d5e7b" text-anchor="middle" font-family="Instrument Sans, sans-serif" font-size="16" font-weight="600">${regimeTitle} (d/D = ${ratio.toFixed(3)})</text></svg>`;

  let geoNote = "";
  if (geo && geo !== "unconstrained" && geo !== "auto") geoNote = ` &middot; Setting: ${$("geo-setting").selectedOptions[0].textContent}`;
  else if (lat !== null && lon !== null) geoNote = ` &middot; Coordinates: ${signed(lat, 2)}°, ${signed(lon, 2)}°`;
  note.innerHTML = `Shape guide only. Rim ${fmtSI(rim, "m")}${depth ? `, depth ${fmtSI(depth, "m")}` : ", typical depth"}${geoNote}.`;

  $("live-ratio").textContent = depth !== null ? (depth / rim).toFixed(3) : "not entered";
  $("live-regime").textContent = regimeLabel(rim);
  let gText = $("geo-setting").selectedOptions[0].textContent;
  if ((geo === "auto") && lat !== null && lon !== null) gText = `From coordinates (${signed(lat, 1)}°, ${signed(lon, 1)}°)`;
  else if (geo === "auto") gText = "No coordinates entered";
  $("live-geo").textContent = gText;
  $("live-status").textContent = depthCheck(rim, depth, floorD, peakH);
}

function regimeLabel(rim) {
  if (rim > 1e6) return "Larger than 1000 km: beyond known scaling";
  if (rim >= 3e5) return "Basin";
  if (rim >= 17000) return "Complex crater";
  if (rim >= ONSET_LO_M) return "Between simple and complex";
  return "Simple bowl";
}

// ---------------------------------------------------------------- results
function decision(j) {
  const flags = j.flags || [];
  const rs = j.result_status || { reliable: true, reasons: [] };
  const ev0 = j.input.event || {};
  const given = (k) => ev0[k] !== null && ev0[k] !== undefined;
  const independent = ["velocity_m_s", "mass_kg", "flash_energy_j", "crustal_thinning_diameter_km"].some(given);
  const uInformed = independent && j.quantities.log10_velocity_m_s.status !== "prior_dominated";
  const pCx = (j.collapse && j.collapse.p_complex) || 0;
  if (!rs.reliable) return ["Not reliable", "status-bad", `${plainReasons(rs.reasons)} The ranges below are shown for diagnosis only.`];
  if (flags.some((f) => /not smaller than/.test(f))) return ["Check the measurements", "status-warn", "One of the entered sizes is not smaller than the rim diameter (or the peak is not lower than the depth), so the input is inconsistent."];
  if (uInformed) return ["Constrained by independent data", "status-ok", given("crustal_thinning_diameter_km") ? "The thinned-crust measurement and the rim together constrain the speed, and with it the mass." : "The independent measurements entered above constrain the speed, and with it the mass."];
  if (pCx > 0.5) return ["Complex crater", "status-neutral", "Speed and angle come from the prior, so the size and mass ranges stay wide."];
  const ev = j.input.event || {};
  const free = ["speed"];
  if ((ev.elev_deg === null || ev.elev_deg === undefined) && !ev.ejecta_pattern) free.push("angle");
  if (ev.delta_kg_m3 === null || ev.delta_kg_m3 === undefined) free.push("impactor density");
  const list = free.length > 1 ? `${free.slice(0, -1).join(", ")} and ${free[free.length - 1]}` : free[0];
  return ["Size and speed trade off", "status-neutral", `The diameter fixes one combination of mass and speed; the ${list} ${free.length > 1 ? "come" : "comes"} from the prior.`];
}

function insightText(j) {
  const Q = j.quantities;
  const m = Q.log10_mass_kg; const dp = Q.log10_diameter_m; const u = Q.log10_velocity_m_s; const e = Q.log10_energy_j;
  const fmtR = (k, q) => `${fmtQ(k, q.q05)} to ${fmtQ(k, q.q95)}`;
  let t = `Posterior median impactor mass ${fmtQ("log10_mass_kg", m.median)} (90% credible range ${fmtR("log10_mass_kg", m)}), diameter ${fmtQ("log10_diameter_m", dp.median)} and impact energy ${fmtQ("log10_energy_j", e.median)}.`;
  if (u.status === "prior_dominated") t += ` These assume an impact speed of ${fmtR("log10_velocity_m_s", u)} from the prior, which the crater does not constrain.`;
  else t += ` Impact speed ${fmtQ("log10_velocity_m_s", u.median)} (90% credible range ${fmtR("log10_velocity_m_s", u)}).`;
  t += ` Across the other scaling constants and impactor types, the 90% mass range spans ${fmtQ("log10_mass_kg", m.envelope90[0])} to ${fmtQ("log10_mass_kg", m.envelope90[1])}.`;
  return t;
}

function renderVerdict(j, input) {
  const [label, cls, sub] = decision(j);
  const state = document.createElement("span");
  state.className = `reading-status ${cls}`;
  state.textContent = label;
  $("decision-tag").replaceChildren(state);
  // one connected summary: the estimate, what constrains it, then the caveats
  const summary = $("summary");
  summary.replaceChildren();
  [insightText(j), sub, ...plainNotes(j.flags, j)].forEach((html) => {
    const li = document.createElement("li"); li.innerHTML = html; summary.appendChild(li);
  });

  const site = j.input.site;

  const mc = j.morphometry_checks;
  const dd = mc.depth_m.observed_dD;
  $("diag-morph").innerHTML = `
    <div class="diag-item"><span class="diag-label">Rim diameter</span><span class="diag-val">${nw(fmtSI(input.rim, "m"))}</span></div>
    <div class="diag-item"><span class="diag-label">Depth</span><span class="diag-val">${mc.depth_m.observed !== null ? nw(fmtSI(mc.depth_m.observed, "m")) : "Not entered"}</span></div>
    <div class="diag-item"><span class="diag-label">Depth / diameter</span><span class="diag-val">${dd !== null ? dd.toFixed(3) : "Not entered"}</span></div>
    <div class="diag-item"><span class="diag-label">Depth check</span><span class="diag-val">${depthCheck(input.rim, input.depth, input.floorD, input.peakH)}</span></div>
    <div class="diag-item"><span class="diag-label">Rim height</span><span class="diag-val">${mc.rim_height_m.observed !== null ? nw(fmtSI(mc.rim_height_m.observed, "m")) : "Not entered"}</span></div>`;

  const topCls = Object.entries(j.class_probabilities).sort((a, b) => b[1] - a[1])[0][0];
  $("diag-geo").innerHTML = `
    <div class="diag-item"><span class="diag-label">Latitude</span><span class="diag-val">${input.lat !== null ? input.lat.toFixed(2).replace("-", "&minus;") + "&deg;" : "Not entered"}</span></div>
    <div class="diag-item"><span class="diag-label">Longitude</span><span class="diag-val">${input.lon !== null ? input.lon.toFixed(2).replace("-", "&minus;") + "&deg;" : "Not entered"}</span></div>
    <div class="diag-item"><span class="diag-label">Chance of mare basalt below</span><span class="diag-val">${(site.p_mare * 100).toFixed(0)}%</span></div>
    <div class="diag-item"><span class="diag-label">Loose layer thickness</span><span class="diag-val">about 5 m (not mapped)</span></div>
    <div class="diag-item"><span class="diag-label">Most likely ground</span><span class="diag-val">${CLASS_NAME[topCls]}</span></div>`;

  const ang = j.input.event && j.input.event.elev_deg !== null && j.input.event.elev_deg !== undefined ? 90 - j.input.event.elev_deg : null;
  const melt = mc.melt_volume_m3;
  $("diag-research").innerHTML = `
    <div class="diag-item"><span class="diag-label">Crater type</span><span class="diag-val">${regimeLabel(input.rim)}</span></div>
    <div class="diag-item"><span class="diag-label">Central peak height</span><span class="diag-val">${mc.central_peak_height_m.observed ? nw(fmtSI(mc.central_peak_height_m.observed, "m")) : "Not entered"}</span></div>
    <div class="diag-item"><span class="diag-label">Floor diameter</span><span class="diag-val">${mc.floor_diameter_m.observed ? nw(fmtSI(mc.floor_diameter_m.observed, "m")) : "Not entered"}</span></div>
    <div class="diag-item"><span class="diag-label">Impact angle</span><span class="diag-val">${ang !== null ? ang.toFixed(1) + "&deg; from vertical" : "Unknown"}</span></div>
    <div class="diag-item"><span class="diag-label">Ejecta reach</span><span class="diag-val">${mc.ejecta_radius_m.observed ? nw(fmtSI(mc.ejecta_radius_m.observed, "m")) + ` (${mc.ejecta_radius_m.ratio_to_rim_radius.toFixed(1)} rim radii)` : "Not entered"}</span></div>
    <div class="diag-item"><span class="diag-label">Melt volume</span><span class="diag-val">${melt.observed !== null ? nw(fmtSciHTML(melt.observed, 2) + " m&sup3;") + " entered, " : ""}expected ${nw(fmtSciHTML(melt.model_q05_q50_q95[1], 2) + " m&sup3;")}</span></div>
    ${basinRows(j)}`;

  const rel = j.mass_velocity_relation;
  $("invariant-card").hidden = false;
  $("invariant-formula").innerHTML = `<i>m</i> &asymp; ${fmtSciHTML(10 ** rel.log10_mass_at_20km_s, 2)} kg &middot; (<i>U</i> / 20 km/s)<sup>${signed(rel.exponent, 2)}</sup>`;
  $("degradation-note").innerHTML = `Fitted to the possible impactors; they scatter about the curve by ${rel.residual_sd_dex.toFixed(2)} dex (&times;${(10 ** rel.residual_sd_dex).toFixed(2)}) because of the ground, the angle and the scaling constants. Theory gives an exponent of about &minus;1.2 in loose ground and &minus;1.65 in rock.`;
}

function basinRows(j) {
  const b = j.basin;
  if (!b || !b.log10_coupling_C) return "";
  const c = b.log10_coupling_C;
  const tp = b.thermal_class_probabilities || {};
  const tpText = Object.entries(tp).map(([k, v]) => `${k} ${Math.round(100 * v)}%`).join(", ");
  return `<div class="diag-item"><span class="diag-label">Size-speed measure L v<sup>0.58</sup></span><span class="diag-val">${(10 ** c.median).toFixed(0)} (90%: ${(10 ** c.q05).toFixed(0)} to ${(10 ** c.q95).toFixed(0)})</span></div>
    <div class="diag-item"><span class="diag-label">Crust temperature then</span><span class="diag-val">${tpText || "n/a"}</span></div>`;
}

function bar(key, q, bounds) {
  const b = bounds[key];
  if (!b) return "";
  const [lo, hi] = b;
  const left = Math.max(0, ((q.q05 - lo) / (hi - lo)) * 100);
  const width = Math.max(((q.q95 - q.q05) / (hi - lo)) * 100, 0.4);
  const medPos = ((q.median - lo) / (hi - lo)) * 100;
  return `<div class="cibar" aria-label="90 percent range within the prior range"><div class="ci" style="left:${left}%;width:${Math.min(width, 100 - left)}%"></div><div class="med" style="left:${medPos}%"></div></div>`;
}

// mass, energy and momentum are computed from the sampled diameter, density and speed, so they have no prior box of their own
const DERIVED_NOTE = {
  log10_mass_kg: '<span class="derived-note">Derived from diameter and density</span>',
  log10_energy_j: '<span class="derived-note">Derived from mass and speed</span>',
  log10_momentum_kg_m_s: '<span class="derived-note">Derived from mass and speed</span>',
};
function renderTable(j) {
  const rows = $("rows"); rows.replaceChildren();
  const ev = j.input.event || {};
  const entered = {
    angle_from_vertical_deg: ev.elev_deg !== null && ev.elev_deg !== undefined,
    log10_velocity_m_s: ev.velocity_m_s !== null && ev.velocity_m_s !== undefined,
    log10_density_kg_m3: ev.delta_kg_m3 !== null && ev.delta_kg_m3 !== undefined,
    log10_mass_kg: ev.mass_kg !== null && ev.mass_kg !== undefined,
  };
  const hasPattern = ev.ejecta_pattern !== null && ev.ejecta_pattern !== undefined;
  const anyEntered = Object.values(entered).some(Boolean) || hasPattern || (ev.flash_energy_j !== null && ev.flash_energy_j !== undefined);
  const add = (key, label, derived) => {
    const q = j.quantities[key];
    let [stext, scls] = STATUS[q.status] || [q.status, "assumed"];
    if (entered[key]) [stext, scls] = ["Measured", "data-informed"];
    else if (key === "angle_from_vertical_deg" && hasPattern && q.status !== "prior_dominated") stext = "From the ejecta pattern";
    else if (anyEntered && scls === "data-informed") stext = "Set by crater and measurements";
    const tr = document.createElement("tr");
    if (derived) tr.className = "derived-row";
    let mid = fmtQ(key, q.median);
    if (key === "log10_energy_j") mid += `<br><span class="sub-note">${fmtEnergyTNT(10 ** q.median / 4.184e15)}</span>`;
    tr.innerHTML = `
      <td>${label}</td>
      <td><span class="status ${scls}" title="${q.explanation}">${stext}</span></td>
      <td class="numeric">${mid}</td>
      <td class="numeric">${fmtQ(key, q.q05)} to ${fmtQ(key, q.q95)}<br><span class="sub-note">other assumptions: ${fmtQ(key, q.envelope90[0])} to ${fmtQ(key, q.envelope90[1])}</span></td>
      <td class="col-bar">${derived ? DERIVED_NOTE[key] : bar(key, q, j.prior_bounds)}</td>`;
    rows.appendChild(tr);
  };
  PARAMS.forEach(([k, , label]) => add(k, label, false));
  DERIVED.forEach(([k, , label]) => add(k, label, true));
}

function renderClasses(j) {
  const wrap = $("classes"); wrap.replaceChildren();
  const entries = Object.entries(j.class_probabilities).sort((a, b) => b[1] - a[1]);
  entries.forEach(([name, p]) => {
    const pct = Math.round(p * 100);
    const row = document.createElement("div");
    row.className = "clsbar";
    row.innerHTML = `<span>${CLASS_NAME[name]}</span><div><div class="bar" style="width:${pct}%"></div></div><span class="pct">${pct}%</span>`;
    wrap.appendChild(row);
  });
  $("classes-note").textContent = "Follows from the crater size compared with the thickness of the loose surface layer, and from the location. The diameter itself cannot tell the ground types apart.";
}

function buildRadii(sampleCraters) {
  const rMax = Math.max(...sampleCraters.map((c) => c.rim_diameter_m)) * 0.75;
  return Array.from({ length: 161 }, (_, i) => rMax * i / 160);
}

function profileCurve(c, radii) {
  const R = c.rim_diameter_m / 2; const sig = 0.09 * R;
  const c0 = Math.exp(-(R * R) / (2 * sig * sig));
  const effectiveDepth = c.depth_m + c.rim_height_m * c0;
  return {
    values: radii.map((r) => {
      const hRim = c.rim_height_m * Math.exp(-((r - R) ** 2) / (2 * sig * sig));
      const u = Math.max(0, 1 - (r / (0.82 * R)) ** 2);
      return hRim - effectiveDepth * (u ** 1.25);
    }),
  };
}

// draw charts at the width they are shown at, so tick labels keep their real size in narrow cards
function plotWidth(el) {
  const cs = getComputedStyle(el);
  const w = el.clientWidth - parseFloat(cs.paddingLeft || 0) - parseFloat(cs.paddingRight || 0);
  return w > 200 ? Math.round(w) : 560;
}
let lastHist = null, resizeTimer = null, lastW = innerWidth;
addEventListener("resize", () => {
  if (!lastHist || Math.abs(innerWidth - lastW) < 40) return;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { lastW = innerWidth; renderEvidence(...lastHist); }, 200);
});
function renderEvidence(j, input) {
  const H = { logDp: "log10_diameter_m", logU: "log10_velocity_m_s", logDelta: "log10_density_kg_m3", logY: "log10_strength_pa", logRhoT: "log10_target_density_kg_m3", logM: "log10_mass_kg", logE: "log10_energy_j" };
  for (const [slotId, key] of Object.entries(H)) {
    const slot = $(`hist-${slotId}`);
    if (!slot) continue;
    const m = j.marginals[key]; const q = j.quantities[key];
    histogram(slot, { edges: m.edges, counts: m.counts, prior: m.prior_counts || null, xLabel: AXIS[key], median: q.median, ci: [q.q05, q.q95], width: plotWidth(slot), height: 220 });
  }
  lastHist = [j, input];
  const xs = j.scatter.map((r) => r[0]); const ys = j.scatter.map((r) => r[1]);
  scatter($("scatter"), { xs, ys, xLabel: AXIS.log10_diameter_m, yLabel: AXIS.log10_velocity_m_s, xMedian: median(xs), width: plotWidth($("scatter")), height: 280 });
  const C = j.correlations; const pairs = [];
  C.names.forEach((a, i) => C.names.slice(i + 1).forEach((b, n) => pairs.push([a, b, C.matrix[i][i + n + 1]])));
  pairs.sort((a, b) => Math.abs(b[2]) - Math.abs(a[2]));
  $("corr-note").textContent = `A smaller impactor must be faster to make the same crater. Strongest links: ${pairs.slice(0, 3).map(([a, b, v]) => `${SHORT[a]} and ${SHORT[b]} (${v >= 0 ? "+" : "\u2212"}${Math.abs(v).toFixed(2)})`).join(", ")}.`;
  const pCx = (j.collapse && j.collapse.p_complex) || 0;
  if (pCx > 0.5 || input.rim >= ONSET_LO_M) {
    // the sampled shapes use the fresh simple-crater depth ratio, which does not describe terraced craters or basins
    $("profiles").replaceChildren();
    $("profiles-note").textContent = `Not drawn for this crater. The sample shapes use the fresh simple-crater depth/diameter ratio of ${MODEL_DD_TEXT(j)}, which does not apply to complex craters and basins, whose floors are much shallower relative to their width.`;
    return;
  }
  const radii = buildRadii(j.sample_craters);
  let observed = null;
  if (input.depth !== null) {
    const obs = { rim_diameter_m: input.rim, depth_m: input.depth, rim_height_m: input.rh !== null ? input.rh : 0.036 * input.rim };
    observed = { rim_radius: input.rim / 2, curve: profileCurve(obs, radii).values };
  } else {
    observed = { rim_radius: input.rim / 2 };
  }
  profileChart($("profiles"), { radii, curves: j.sample_craters.map((c) => profileCurve(c, radii)), observed, width: plotWidth($("profiles")), height: 280 });
  $("profiles-note").textContent = input.depth !== null
    ? "Blue: craters made by a sample of the possible impactors, drawn with a simple bowl shape. Dashed: the shape you entered."
    : "Craters made by a sample of the possible impactors, drawn with a simple bowl shape.";
}

// first-order variance shares, small ones pooled, plus the remainder that makes the column sum to exactly 1
function budgetRows(shares) {
  const first = Object.entries(shares).filter(([k]) => k !== "non-linear / interaction").sort((x, y) => y[1] - x[1]);
  const sumFirst = first.reduce((a, [, v]) => a + v, 0);
  const small = first.filter(([, v]) => v < 0.005).reduce((a, [, v]) => a + v, 0);
  const rows = first.filter(([, v]) => v >= 0.005).map(([k, v]) => [BUDGET_NAME[k] || k, v]);
  if (small > 0) rows.push(["Other factors (each below 0.5%)", small]);
  rows.push(["Correlations between factors and non-linear remainder", 1 - sumFirst]);
  return { rows, sumFirst };
}
const MODEL_DD_TEXT = (j) => {
  const v = j.morphometry_checks && j.morphometry_checks.depth_m && j.morphometry_checks.depth_m.model_dD;
  return v ? v.toFixed(2) : "about 0.2";
};
function renderSensitivity(j) {
  const rows = $("scenario-rows"); rows.replaceChildren();
  for (const s of j.scenarios) {
    if (s.posterior_weight < 0.001) continue;
    const q = s.quantiles.log10_mass_kg;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${POP_NAME[s.population] || s.population}</td><td>${PKG_NAME[s.package] || s.package}</td><td class="numeric">${Math.round(100 * s.posterior_weight)}%<br><span class="sub-note">prior ${Math.round(100 * s.prior_weight)}%</span></td><td class="numeric">${fmtQ("log10_mass_kg", q[2])}</td><td class="numeric">${fmtQ("log10_mass_kg", q[0])} to ${fmtQ("log10_mass_kg", q[4])}</td>`;
    rows.appendChild(tr);
  }
  const b = $("budget-rows"); b.replaceChildren();
  const B = j.uncertainty_budget_log10_mass;
  const { rows: rowsB, sumFirst } = budgetRows(B.shares);
  const pctS = (v) => `${v < 0 ? "&minus;" : ""}${Math.abs(100 * v).toFixed(Math.abs(v) < 0.1 ? 1 : 0)}%`;
  for (const [name, v] of rowsB) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${name}</td><td class="numeric">${pctS(v)}</td>`;
    b.appendChild(tr);
  }
  const tr = document.createElement("tr");
  tr.className = "total-row";
  tr.innerHTML = `<td>Total variance of log<sub>10</sub> mass (${B.total_var.toFixed(3)} dex&sup2;, standard deviation ${Math.sqrt(B.total_var).toFixed(2)} dex)</td><td class="numeric">100%</td>`;
  b.appendChild(tr);
  $("budget-note").innerHTML = `Each factor's share is the variance it explains on its own (squared standardised coefficient of a linear fit of log<sub>10</sub> mass to all factors). The crater ties the factors together in the posterior, so these single-factor shares can overlap; the correlation row carries the difference${sumFirst > 1 ? " and is negative here because the single-factor shares add up to " + Math.round(100 * sumFirst) + "%" : ""}, so the column always sums to 100%.`;
}

function renderAll(j, input) {
  $("out").hidden = false; // shown first, so the charts can be drawn at their real width
  renderVerdict(j, input); renderTable(j); renderClasses(j); renderEvidence(j, input); renderSensitivity(j);
  stackTables($("out"));
  $("meta-line").textContent = `${j.n_posterior_samples.toLocaleString("en-US")} posterior samples over ${j.diagnostics.n_scenarios} combinations of impactor type and scaling constants.`;
  $("out").hidden = false;
}

function buildPackages(opts) {
  const box = $("pkgs");
  if (!box) return;
  box.replaceChildren();
  for (const [k, p] of Object.entries(opts.packages)) {
    const lab = document.createElement("label");
    lab.className = "pkg-option";
    const cb = document.createElement("input");
    cb.type = "checkbox"; cb.value = k; cb.checked = opts.default_packages.includes(k);
    lab.append(cb, document.createTextNode(` ${PKG_NAME[k] || p.label}`));
    box.appendChild(lab);
  }
}

// uncertainties are entered as a percentage; the engine works in log10 units
const pctToDex = (pct) => Math.log10(1 + pct / 100);

function payload(input) {
  const popSel = $("pop").value;
  const pop = popSel === "artificial_calibrated" ? "artificial" : popSel;
  const psec = Math.min(Math.max(value("psec") ?? 0, 0), 100) / 100;
  const prim = pop === "both" ? { asteroidal: 0.5, meteoroid: 0.5 } : { [pop]: 1 };
  const pops = {};
  for (const [k, v] of Object.entries(prim)) pops[k] = v * (1 - psec);
  if (psec > 0) pops.secondary = psec;
  const pk = [...document.querySelectorAll("#pkgs input:checked")].map((c) => c.value);
  if (!pk.length) throw new Error("Select at least one set of scaling constants.");
  const ev = {};
  if (input.angle !== null) { ev.angle_from_vertical_deg = input.angle; ev.elevation_sigma_deg = value("angle-s") ?? 5; }
  if (value("ev-u") !== null) { ev.velocity_km_s = value("ev-u"); ev.velocity_sigma_rel = (value("ev-us") ?? 10) / 100; }
  if (value("ev-m") !== null) { ev.mass_kg = value("ev-m"); ev.mass_sigma_dex = pctToDex(value("ev-ms") ?? 25.9); }
  if (value("ev-rho") !== null) ev.impactor_density_kg_m3 = value("ev-rho");
  if (value("ev-f") !== null) {
    ev.flash_energy_j = value("ev-f");
    ev.flash_definition = $("ev-fdef").value;
    ev.flash_sigma_dex = pctToDex(value("ev-fs") ?? 41.3);
  }
  const body = {
    rim_diameter_m: input.rim,
    sigma_meas_dex: pctToDex(value("sd") ?? 7),
    geological_setting: input.geo,
    latitude_deg: input.lat, longitude_deg: input.lon,
    depth_m: input.depth, rim_height_m: input.rh,
    central_peak_height_m: input.peakH, floor_diameter_m: input.floorD,
    ejecta_radius_m: input.ejectaR, melt_volume_m3: input.meltVol,
    populations: pops, packages: pk,
    ejecta_pattern: $("ejecta-pattern").value || null,
    sigma_mf_dex: pctToDex(value("smf") ?? 25.9),
    mass_prior_b: $("mb").value === "" ? null : parseFloat($("mb").value),
    angle_q_min: value("q-lo") ?? 0.5, angle_q_max: value("q-hi") ?? 1.0,
  };
  if ($("tclass").value) body.target_class = $("tclass").value;
  if (value("ell") !== null) body.ellipticity = value("ell");
  if ($("sec-shape").checked) {
    if (input.depth === null || value("ell") === null) throw new Error("To estimate the chance of a secondary crater, enter both the depth and the elongation.");
    body.secondary_from_morphometry = true;
  }
  if (popSel === "artificial_calibrated") body.spacecraft_calibration = true;
  if (value("dthin") !== null) {
    body.crustal_thinning_diameter_km = value("dthin");
    body.crustal_thinning_sigma_rel = (value("dthin-s") ?? 10) / 100;
    if ($("thermal").value) body.thermal_class = $("thermal").value;
  }
  if ($("rocky").value) body.rocky_ejecta = $("rocky").value === "true";
  if (Object.keys(ev).length) body.event = ev;
  return body;
}

let runSeq = 0;
async function run(event) {
  event.preventDefault();
  const seq = ++runSeq;
  setErr("err", "");
  $("out").hidden = true;
  const input = {
    rim: value("rim"), depth: value("depth"), rh: value("rh"),
    geo: $("geo-setting").value, lat: value("lat"), lon: value("lon"),
    peakH: value("peak-h"), floorD: value("floor-d"), ejectaR: value("ejecta-r"),
    angle: value("angle"), meltVol: value("melt-vol"), pattern: $("ejecta-pattern").value,
  };
  if (!(input.rim > 0)) { setErr("err", "Enter a rim diameter greater than zero."); return; }
  for (const el of formEl.querySelectorAll('input[type="number"]')) {
    if (!el.value.trim()) continue;
    const v = Number(el.value), lo = el.min === "" ? -Infinity : Number(el.min), hi = el.max === "" ? Infinity : Number(el.max);
    const name = (el.closest(".form-field")?.querySelector(".field-label")?.childNodes[0]?.textContent || el.id).trim();
    if (!Number.isFinite(v)) { setErr("err", `${name}: enter a number.`); el.focus(); return; }
    if (v < lo || v > hi) {
      setErr("err", `${name} must be ${Number.isFinite(lo) && Number.isFinite(hi) ? `between ${lo.toLocaleString("en-US")} and ${hi.toLocaleString("en-US")}` : Number.isFinite(lo) ? `at least ${lo.toLocaleString("en-US")}` : `at most ${hi.toLocaleString("en-US")}`}.`);
      el.closest("details")?.setAttribute("open", ""); el.focus(); return;
    }
  }
  if ((value("q-lo") ?? 0.5) > (value("q-hi") ?? 1)) { setErr("err", "In the angle effect, the first value must not exceed the second."); return; }
  if (input.rim > 3e6) { setErr("err", "Rim diameters above 3000 km are not accepted."); return; }
  if (input.angle !== null && (input.angle < 0 || input.angle >= 90)) { setErr("err", "The angle from vertical must be from 0 to 90 degrees."); return; }
  $("run").disabled = true;
  $("run").querySelector("span").textContent = "Working…";
  try {
    const j = await fetchJSON("/api/v2/infer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload(input)) });
    if (seq !== runSeq) return;
    renderAll(j, input);
    $("out").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    if (seq !== runSeq) return;
    setErr("err", `No result: ${error.message.replace(/^HTTP \d+: /, "")}`);
  } finally {
    if (seq === runSeq) {
      $("run").disabled = false;
      $("run").querySelector("span").textContent = "Estimate the impactor";
    }
  }
}

const formEl = $("f");
formEl.addEventListener("submit", run);

const FIELD_DEFAULTS = { "ev-us": "10", "angle-s": "5", "ev-ms": "25.9", "ev-fs": "41.3", "dthin-s": "10", psec: "0", smf: "25.9", "q-lo": "0.5", "q-hi": "1" };
document.querySelectorAll(".preset-chip").forEach((button) => button.addEventListener("click", () => {
  const d = button.dataset;
  const set = { rim: d.rim, depth: d.depth, rh: d.rh, lat: d.lat, lon: d.lon, "peak-h": d.peakh, "floor-d": d.floord,
    "ejecta-r": d.ejectar, "melt-vol": d.meltvol, angle: d.angle, "ev-u": d.u, "ev-rho": "", "ev-m": "", "ev-f": d.flash,
    dthin: d.dthin, ell: "" };
  for (const [id, v] of Object.entries(set)) $(id).value = v || "";
  for (const [id, v] of Object.entries(FIELD_DEFAULTS)) $(id).value = v;
  if (d.us) $("ev-us").value = d.us;
  if (d.as) $("angle-s").value = d.as;
  if (d.fs) $("ev-fs").value = (100 * (10 ** parseFloat(d.fs) - 1)).toFixed(1);
  $("geo-setting").value = d.geo || "unconstrained";
  $("ejecta-pattern").value = d.pattern || "";
  $("rocky").value = "";
  $("ev-fdef").value = d.fdef || "luminous_range_integrated";
  $("thermal").value = d.thermal || "";
  $("pop").value = d.pop || "asteroidal";
  $("tclass").value = ""; $("mb").value = ""; $("sec-shape").checked = false;
  $("event-panel").open = Boolean(d.u || d.flash || d.angle);
  $("research-panel").open = Boolean(d.pattern);
  $("basin-panel").open = Boolean(d.dthin);
  $("shape-panel").open = Boolean(d.depth || d.peakh);
  measurementGeometry();
  formEl.requestSubmit();
}));

["rim", "depth", "rh", "lat", "lon", "peak-h", "floor-d", "ejecta-r", "angle", "melt-vol"].forEach((id) => {
  const el = $(id);
  if (el) el.addEventListener("input", measurementGeometry);
});
$("geo-setting").addEventListener("change", measurementGeometry);

fetchJSON("/api/v2/options").then((o) => {
  buildPackages(o);
  if (o.morphometry && o.morphometry.fresh_dD_range) { FRESH_DD = o.morphometry.fresh_dD_range; measurementGeometry(); }
}).catch((e) => setErr("err", `Could not load the model options: ${e.message}`));
measurementGeometry();
const refreshRestoredGeometry = () => setTimeout(measurementGeometry, 250);
window.addEventListener("load", refreshRestoredGeometry, { once: true });
window.addEventListener("pageshow", refreshRestoredGeometry);
