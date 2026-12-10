import { fmtSI, fmtSciHTML, fmtEnergyTNT } from "./lib/format.js?v=2.2.11";
import { profileChart } from "./lib/charts.js?v=2.2.11";

const $ = (id) => document.getElementById(id);

const REGIME_NAME = { gravity: "Gravity", intermediate: "Gravity and strength", strength: "Strength" };
const NOTE_TEXT = [
  [/^Speed below/, "The speed is below a few km/s, where crater scaling has not been tested."],
  [/^Angle more than 75/, "The impact is very oblique, where crater scaling does not apply well."],
  [/^Very low impactor density/, "The impactor is very light for its size, like a hollow spacecraft, which crater scaling does not describe well."],
  [/^Cratering efficiency/, "This combination lies outside the range of the experiments behind the scaling constants."],
];
const FIELD = { impactor_diameter_m: "Impactor diameter", velocity_km_s: "Impact speed", impactor_density_kg_m3: "Impactor density",
  target_density_kg_m3: "Ground density", target_strength_pa: "Ground strength", angle_from_vertical_deg: "Angle from vertical" };
const nw = (s) => `<span class="nw">${s}</span>`;

const REGIME_TEXT = {
  gravity: "The Moon's gravity, not the strength of the ground, stopped the crater from growing.",
  intermediate: "Both gravity and the strength of the ground limited the crater's growth.",
  strength: "The strength of the ground stopped the crater from growing. Crater scaling is least certain here.",
};

function profileCurve(radii, rimD, depth, rimH, isComplex = false, peakH = 0) {
  const R = rimD / 2;
  const sig = 0.09 * R;
  const c0 = Math.exp(-(R * R) / (2 * sig * sig));
  const D_eff = depth + rimH * c0;
  const floorR = isComplex ? R * 0.40 : 0;
  const peakSig = 0.12 * R;
  return {
    values: radii.map((r) => {
      const hRim = rimH * Math.exp(-((r - R) ** 2) / (2 * sig * sig));
      if (isComplex && floorR > 0) {
        if (r <= floorR) {
          const pk = peakH > 0 ? peakH * Math.exp(-(r * r) / (2 * peakSig * peakSig)) * Math.max(0, 1 - (r / floorR) ** 2) : 0;
          return -depth + pk + hRim;
        } else if (r < R) {
          const w = (r - floorR) / (R - floorR);
          return -depth * (1 - w ** 1.5) + hRim;
        }
        return hRim;
      }
      const inner = 0.82 * R;
      const u = Math.max(0, 1 - (r / inner) ** 2);
      return hRim - D_eff * (u ** 1.25);
    }),
  };
}

function kv(entries) {
  const grid = document.createDocumentFragment();
  for (const [k, v] of entries) {
    const d = document.createElement("div");
    d.className = "kv-row";
    const kk = document.createElement("span");
    kk.className = "k";
    kk.innerHTML = k;
    const vv = document.createElement("span");
    vv.className = "v";
    vv.innerHTML = v;
    d.append(kk, vv);
    grid.appendChild(d);
  }
  return grid;
}

let lastRadii = null;

function render(res) {
  const cx = res.is_complex_crater;
  const Dfin = cx ? res.final_rim_diameter_m : res.rim_diameter_m;
  // complex craters: illustrative depth from Pike's (1974) fresh lunar relation d = 1.044 D^0.301 (km); not an engine output
  const depth = cx ? 1044 * (Dfin / 1000) ** 0.301 : res.depth_m;
  const rimH = cx ? 0.025 * Dfin : res.rim_height_m;
  const rMax = Dfin * 0.8;
  const radii = [];
  for (let i = 0; i <= 200; i++) radii.push((rMax * i) / 200);
  lastRadii = radii;
  const exag = $("exag").checked;
  const curve = profileCurve(radii, Dfin, depth, rimH, cx, cx ? 0.3 * depth : 0);
  if (exag) {
    curve.values = curve.values.map((h) => h * 6);
  }
  profileChart($("xsec"), {
    radii,
    curves: [curve],
    observed: { rim_radius: Dfin / 2 },
    yLabel: exag ? "height (m, depth stretched 6 times)" : "height (m)",
    width: (() => { const el = $("xsec"); const w = el.clientWidth; return w > 200 ? Math.round(w) : 560; })(),
    height: 280,
  });

  const dims = $("dims");
  dims.replaceChildren();
  const range = `${nw(fmtSI(res.rim_diameter_range_m[0], "m"))} to ${nw(fmtSI(res.rim_diameter_range_m[1], "m"))}`;
  dims.append(kv(cx ? [
    ["Rim diameter after collapse", nw(fmtSI(res.final_rim_diameter_m, "m"))],
    ["Rim diameter before collapse", nw(fmtSI(res.rim_diameter_m, "m"))],
    ["Before collapse, all scaling constants", range],
    ["Zone dug out", nw(fmtSI(res.excavation_diameter_m, "m"))],
    ["Typical depth of such craters", nw(fmtSI(depth, "m"))],
  ] : [
    ["Rim diameter", nw(fmtSI(res.rim_diameter_m, "m"))],
    ["With other scaling constants", range],
    ["Depth below the rim", nw(fmtSI(res.depth_m, "m"))],
    ["Rim height", nw(fmtSI(res.rim_height_m, "m"))],
    ["Zone dug out", nw(fmtSI(res.excavation_diameter_m, "m"))],
  ]));

  const pis = $("pis");
  pis.replaceChildren();
  pis.append(kv([
    ["What limited growth", REGIME_NAME[res.regime_label] || res.regime_label],
    ["Gravity number &pi;<sub>2</sub>", fmtSciHTML(res.pi2, 2)],
    ["Strength number &pi;<sub>3</sub>", fmtSciHTML(res.pi3, 2)],
    ["Crater volume number &pi;<sub>V</sub>", (Math.abs(res.pi_volume) >= 0.01 && Math.abs(res.pi_volume) < 1e4 ? Number(res.pi_volume.toPrecision(3)).toLocaleString("en-US") : fmtSciHTML(res.pi_volume, 2))],
    ["Scaling constants", res.package_label],
  ]));
  $("regime-note").textContent = REGIME_TEXT[res.regime_label] || "";

  const dn = $("domain-note");
  dn.replaceChildren();
  const notices = [];
  if (cx) notices.push(Dfin >= 3e5
    ? "This is a basin: it collapsed after forming, which widened it. The drawing shows a typical complex-crater shape only, and the thermal state of the young Moon, which also sets basin size, is not modelled here."
    : "This is a complex crater: it collapsed after forming, which widened it. The drawing shows a typical shape only.");
  if (Dfin > 1e6) notices.push("The crater is larger than 1000 km, beyond the range where crater scaling is known to work.");
  for (const n of res.notes) {
    const rule = NOTE_TEXT.find(([re]) => re.test(n));
    notices.push(rule ? rule[1] : n);
  }
  if (notices.length) {
    const list = document.createElement("ul");
    list.className = "result-notes";
    notices.forEach((s) => { const li = document.createElement("li"); li.textContent = s; list.appendChild(li); });
    dn.appendChild(list);
  }
  const rn = document.createElement("p");
  rn.className = "figure-caption caption-left";
  rn.textContent = cx
    ? "One prediction for the values entered. The estimate page also allows for the uncertain amount of collapse. The range with other scaling constants does not include the natural scatter of real craters."
    : "The model's depth is that of the crater just after it forms; fresh lunar craters settle to about 11 to 17% of their width. The range with other scaling constants does not include the natural scatter of real craters.";
  dn.appendChild(rn);

  const der = $("derived");
  der.replaceChildren();
  const meloshT = res.formation_time_melosh_s || Math.sqrt(res.rim_diameter_m / 1.62);
  const keTNT = fmtEnergyTNT(res.kinetic_energy_j / 4.184e15);
  const p_momentum = res.momentum_kg_m_s;
  const derivedEntries = [
    ["Impactor mass", nw(`${fmtSciHTML(res.impactor_mass_kg, 2)} kg`)],
    ["Impact energy", nw(`${fmtSciHTML(res.kinetic_energy_j, 2)} J`)],
    ["TNT equivalent", nw(keTNT)],
    ["Momentum", nw(`${fmtSciHTML(p_momentum, 2)} kg m/s`)],
    ["Volume of the first crater", nw(`${fmtSciHTML(res.transient_volume_m3, 2)} m&sup3;`)],
    ["Time to form (Holsapple)", nw(fmtSI(res.formation_time_s, "s"))],
    ["Time to dig out (Melosh)", nw(fmtSI(meloshT, "s"))],
  ];
  if (res.ejecta_mass_kg) {
    derivedEntries.push(["Mass thrown out", `${fmtSciHTML(res.ejecta_mass_kg, 2)} kg`]);
  }
  if (res.melt_volume_m3 && res.melt_volume_m3 > 0) {
    derivedEntries.push(["Rock melted", nw(`${fmtSciHTML(res.melt_volume_m3, 2)} m&sup3;`)]);
  }
  der.append(kv(derivedEntries));
}

function clearResults() {
  $("dims")?.replaceChildren();
  $("pis")?.replaceChildren();
  $("derived")?.replaceChildren();
  $("domain-note")?.replaceChildren();
  if ($("regime-note")) $("regime-note").textContent = "";
  $("xsec")?.replaceChildren();
}

let updSeq = 0;
async function update() {
  const seq = ++updSeq;
  const dia = parseFloat($("dia").value);
  const vel = parseFloat($("vel").value);
  const den = parseFloat($("den").value);
  const str = parseFloat($("str").value);
  const tden = parseFloat($("tden").value);
  const ang = parseFloat($("ang").value);
  const mat = parseInt($("mat").value, 10);
  if (!(dia > 0 && vel > 0 && den > 0 && str >= 0 && tden > 0)) {
    setErr("Enter positive numbers. Ground strength may be zero.");
    clearResults();
    return;
  }
  if (!(ang >= 0 && ang < 90)) {
    setErr("The angle from vertical must be from 0 to 90 degrees.");
    clearResults();
    return;
  }
  try {
    const res = await fetchJSON({
      impactor_diameter_m: dia, velocity_km_s: vel, impactor_density_kg_m3: den,
      target_strength_pa: str, target_density_kg_m3: tden, target_class: mat,
      angle_from_vertical_deg: ang, package: $("pkg").value,
    });
    if (seq !== updSeq) return;
    setErr("");
    render(res);
  } catch (e) {
    if (seq !== updSeq) return;
    setErr(`No result: ${e.message.replace(/^HTTP \d+: /, "")}`);
    clearResults();
  }
}

async function fetchJSON(body) {
  let res;
  try {
    res = await fetch("/api/v2/forward_point", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("the server could not be reached. Check the connection and try again.");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      if (Array.isArray(data.detail)) {
        detail = data.detail.map((e) => `${FIELD[(e.loc || []).slice(-1)[0]] || "Input"}: ${(e.msg || "").replace(/^Input should be/, "should be")}`).join("; ");
      } else if (typeof data.detail === "object" && data.detail !== null) {
        detail = JSON.stringify(data.detail);
      } else if (data.detail) {
        detail = data.detail;
      }
    } catch {
    }
    throw new Error(`HTTP ${res.status}: ${detail}`);
  }
  return res.json();
}

function setErr(msg) {
  const box = $("err");
  if (!box) return;
  if (!msg) { box.hidden = true; box.textContent = ""; return; }
  box.hidden = false;
  box.textContent = msg;
}

for (const id of ["dia", "vel", "den", "mat", "str", "tden", "ang", "pkg"]) {
  $(id).addEventListener("input", update);
  $(id).addEventListener("change", update);
}
$("exag").addEventListener("change", update);
document.querySelector("form").addEventListener("submit", (event) => { event.preventDefault(); update(); });
update();

// redraw at the new width when the window is resized
let fwdResize = null, fwdW = innerWidth;
addEventListener("resize", () => {
  if (Math.abs(innerWidth - fwdW) < 40) return;
  clearTimeout(fwdResize);
  fwdResize = setTimeout(() => { fwdW = innerWidth; update(); }, 250);
});
