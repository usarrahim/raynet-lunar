// The Moon page: pick a place on the globe, go down, and plan the coverage there.
import * as THREE from "three";
import { signalColour } from "./colour";
import { Globe } from "./globe";
import { GroundView } from "./ground-view";
import { SCENE, stereo, type Ask, type Ground, type Site } from "./ground";
import { onProgress, predict, warm, type Result } from "./model";
import { findBest } from "./sites";
import { SIZE, coveredShare, groundAt, type Band } from "./terrain";

const TX_DBM = 20, MIN_LOSS = 60;
// 99th percentile of the 6,120 training terrains; steeper ground is new for the network
const STEEP_DEG = 33.5, RELIEF_M = 221;
const PLACES: [string, number, number][] = [
  ["Apollo 11", 0.674, 23.473], ["Apollo 12", -3.012, -23.422], ["Apollo 14", -3.645, -17.471], ["Apollo 15", 26.132, 3.634],
  ["Apollo 16", -8.973, 15.5], ["Apollo 17", 20.191, 30.772], ["Tycho", -43.31, -11.36], ["Copernicus", 9.62, -20.08],
  ["Aristarchus", 23.7, -47.4], ["Plato", 51.6, -9.4], ["Chang'e 4", -45.444, 177.599], ["Chandrayaan-3", -69.373, 32.319],
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const view = $("view"), canvas = $<HTMLCanvasElement>("canvas");
const base = new URL("./", document.baseURI).href;
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
THREE.ColorManagement.enabled = false; // all colours here are display colours already
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setClearColor(0x0b0c0f);
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;

let dirty = true;
const touch = () => { dirty = true; };
const globe = new Globe(base, touch);
const ground = new GroundView(view);
const builder = new Worker(new URL("./ground-worker.ts", import.meta.url), { type: "module" });

let mode: "moon" | "ground" = "moon";
let moving = false; // a flight is running
let sites: Site[] = [];
let pin: { lat: number; lon: number; name: string; site: Site | null } | null = null;

// ---------- small helpers ----------

const spotText = (lat: number, lon: number) =>
  `${Math.abs(lat).toFixed(2)}° ${lat < 0 ? "S" : "N"}, ${Math.abs(lon).toFixed(2)}° ${lon < 0 ? "W" : "E"}`;
const wrap = (lon: number) => ((((lon + 180) % 360) + 360) % 360) - 180;
const status = (text: string) => { $("status").textContent = text; };

function apart(a: { lat: number; lon: number }, b: { lat: number; lon: number }): number {
  const r = Math.PI / 180;
  const c = Math.sin(a.lat * r) * Math.sin(b.lat * r) + Math.cos(a.lat * r) * Math.cos(b.lat * r) * Math.cos((a.lon - b.lon) * r);
  return Math.acos(Math.min(Math.max(c, -1), 1)) / r;
}

function animate(ms: number, step: (t: number) => void): Promise<void> {
  if (calm) { step(1); touch(); return Promise.resolve(); }
  return new Promise((done) => {
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(Math.max((now - start) / ms, 0), 1);
      step(t < 0.5 ? 4 * t * t * t : 1 - (2 - 2 * t) ** 3 / 2);
      touch();
      if (t < 1) requestAnimationFrame(tick); else done();
    };
    requestAnimationFrame(tick);
  });
}

// ---------- the globe ----------

/** The measured region that contains a place, if the whole scene fits inside it. */
function siteAt(lat: number, lon: number): Site | null {
  if (lat > -80) return null;
  const p = stereo(lat, lon);
  return sites.find((s) => {
    const c = (p.x - s.x0) / s.step, r = (s.y0 - p.y) / s.step, m = SCENE / 2 / s.step;
    return c > m && r > m && c < s.cells - m && r < s.cells - m;
  }) ?? null;
}

function setPin(lat: number, lon: number, name = ""): void {
  const site = siteAt(lat, lon);
  if (!site) lat = Math.min(Math.max(lat, -89), 89);
  lon = wrap(lon);
  const close = PLACES.map(([n, a, b]) => ({ n, d: apart({ lat, lon }, { lat: a, lon: b }) })).sort((a, b) => a.d - b.d)[0];
  pin = { lat, lon, site, name: name || (site ? site.name : close.d < 2 ? `Near ${close.n}` : "Your place") };
  $("pinName").textContent = pin.name;
  $("pinPlace").textContent = spotText(lat, lon) + (site ? " · measured terrain" : "");
  $("pin").hidden = false;
  globe.spin = false;
  warm("prior_58");
  warm("raynet_58");
  touch();
}

async function flyTo(lat: number, lon: number, altitude: number, ms: number): Promise<void> {
  const a = { lat: globe.lat, lon: globe.lon, up: Math.log(globe.altitude) };
  const turn = wrap(lon - a.lon), up = Math.log(altitude);
  moving = true;
  await animate(ms, (t) => {
    globe.lat = a.lat + (lat - a.lat) * t;
    globe.lon = wrap(a.lon + turn * t);
    globe.altitude = Math.exp(a.up + (up - a.up) * t);
  });
  moving = false;
}

const labels: { button: HTMLButtonElement; lat: number; lon: number }[] = [];
function addLabel(name: string, lat: number, lon: number, real: boolean): void {
  const button = document.createElement("button");
  button.textContent = name;
  button.type = "button";
  if (real) button.className = "real";
  button.addEventListener("click", (e) => { e.stopPropagation(); void visit(name, lat, lon); });
  $("labels").append(button);
  labels.push({ button, lat, lon });
  $("places").append(Object.assign(document.createElement("option"), { value: name }));
}

async function visit(name: string, lat: number, lon: number): Promise<void> {
  if (moving) return;
  setPin(lat, lon, name);
  await flyTo(lat, lon, Math.min(globe.altitude, 45), 1500);
}

function putLabels(): void {
  const w = view.clientWidth, h = view.clientHeight;
  const taken: [number, number][] = [];
  const set = (el: HTMLElement, p: { x: number; y: number } | null) => {
    const x = p ? ((p.x + 1) / 2) * w : 0, y = p ? ((1 - p.y) / 2) * h : 0;
    const ok = p !== null && x > 0 && y > 40 && x < w - 20 && y < h;
    el.style.visibility = ok ? "visible" : "hidden";
    if (ok) el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
    return ok ? ([x, y] as [number, number]) : null;
  };
  if (pin) {
    const at = set($("pin"), globe.project(pin.lat, pin.lon));
    if (at) $("pin").classList.toggle("left", at[0] > w - 270);
  }
  for (const { button, lat, lon } of labels) {
    const p = globe.project(lat, lon);
    const x = p ? ((p.x + 1) / 2) * w : 0, y = p ? ((1 - p.y) / 2) * h : 0;
    const crowded = taken.some(([a, b]) => Math.abs(a - x) < 96 && Math.abs(b - y) < 20)
      || (pin !== null && apart(pin, { lat, lon }) < 0.3);
    const at = set(button, crowded ? null : p);
    if (at) { taken.push(at); button.style.transform += " translate(-3px, -50%)"; }
  }
}

// ---------- the ground ----------

let terrain: Ground | null = null;
let windowHeight = new Float32Array(SIZE * SIZE); // 256 x 256 m around the transmitter, lowest point = 0
let corner = { x: -128, z: -128 }; // metres of the first window pixel
let tx = { x: 0, z: 0 };
let band: Band = "58";
let result: (Result & { model: string }) | null = null;
let ticket = 0, searching = false, timer = 0;

const limitLoss = () => TX_DBM - Number($<HTMLInputElement>("limit").value);
const agl = () => Number($<HTMLInputElement>("height").value);

function cutWindow(): void {
  const clamp = (v: number) => Math.min(Math.max(Math.round(v) - SIZE / 2, -SCENE / 2), SCENE / 2 - SIZE);
  corner = { x: clamp(tx.x), z: clamp(tx.z) };
  let low = Infinity, high = -Infinity;
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const v = ground.height[(corner.z + r + SCENE / 2) * SCENE + corner.x + c + SCENE / 2];
      windowHeight[r * SIZE + c] = v;
      low = Math.min(low, v); high = Math.max(high, v);
    }
  }
  for (let i = 0; i < windowHeight.length; i++) windowHeight[i] -= low;
  const slopes: number[] = [];
  for (let r = 1; r < SIZE - 1; r += 4) for (let c = 1; c < SIZE - 1; c += 4) {
    const i = r * SIZE + c;
    slopes.push(Math.hypot(windowHeight[i + 1] - windowHeight[i - 1], windowHeight[i + SIZE] - windowHeight[i - SIZE]) / 2);
  }
  slopes.sort((a, b) => a - b);
  const median = (Math.atan(slopes[slopes.length >> 1]) * 180) / Math.PI;
  $("warning").textContent = median > STEEP_DEG || high - low > RELIEF_M
    ? "This ground is steeper than almost all the training terrains, so the prediction can be less accurate." : "";
}

const colours = new Uint8Array(SIZE * SIZE * 4);
function paint(): void {
  const limit = limitLoss(), dbm = TX_DBM - limit;
  $("limitOut").textContent = `${dbm} dBm`;
  $("heightOut").textContent = `${agl().toFixed(1)} m`;
  $("ticks").replaceChildren(...[`${dbm} dBm`, `${Math.round((dbm + TX_DBM - MIN_LOSS) / 2)}`, `${TX_DBM - MIN_LOSS} dBm`]
    .map((t) => Object.assign(document.createElement("span"), { textContent: t })));
  colours.fill(0);
  if (result) {
    for (let i = 0; i < result.pl.length; i++) {
      const loss = result.pl[i];
      if (loss > limit) continue;
      const [r, g, b] = signalColour((limit - loss) / (limit - MIN_LOSS));
      colours[4 * i] = r; colours[4 * i + 1] = g; colours[4 * i + 2] = b; colours[4 * i + 3] = 255;
    }
    $("share").textContent = `${(100 * coveredShare(result.pl, limit)).toFixed(0)}%`;
    $("source").textContent = result.model.startsWith("raynet")
      ? `Predicted by RayNet in ${(result.ms / 1000).toFixed(2)} s on your device.`
      : "Quick physics estimate. RayNet is next.";
  } else {
    $("share").textContent = "–";
    $("source").textContent = "";
  }
  ground.paint(colours, corner.x, corner.z);
  touch();
}

function fail(error: unknown): void {
  console.error(error);
  status("The model could not run. Reload the page to try again.");
}

async function update(full: boolean): Promise<void> {
  const mine = ++ticket;
  clearTimeout(timer);
  const row = tx.z - corner.z, col = tx.x - corner.x;
  const place: [number, number, number] = [row, col, groundAt(windowHeight, row, col) + agl()];
  const height = windowHeight.slice();
  const run = async (model: string) => {
    const answer = await predict(model, height, place);
    if (mine !== ticket) return false;
    result = { ...answer, model };
    paint();
    return true;
  };
  try {
    if (!(await run(`prior_${band}`)) || !full) return;
    if (!$("status").textContent) status("RayNet is working…");
    if (await run(`raynet_${band}`)) status("");
  } catch (error) { if (mine === ticket) fail(error); }
}

let waveRun = 0;
function sendWave(): void {
  const mine = ++waveRun;
  ground.wave = calm ? 999 : 0;
  if (!calm) void animate(1700, (t) => { if (mine === waveRun) ground.wave = t < 1 ? t * 380 : 999; });
}

let moves = 0;
/** Slide the camera so that the square around the transmitter stays in view. */
function follow(): void {
  const mine = ++moves, from = ground.controls.target.clone(), last = from.clone();
  const goal = new THREE.Vector3(tx.x, ground.at(tx.x, tx.z), tx.z), now = new THREE.Vector3();
  void animate(900, (t) => {
    if (mode !== "ground" || mine !== moves) return;
    now.lerpVectors(from, goal, t);
    ground.camera.position.add(now).sub(last);
    ground.controls.target.copy(now);
    last.copy(now);
  });
}

/** Put the transmitter somewhere. The window follows it, unless `keep` is set. */
function place(x: number, z: number, full: boolean, keep = false): void {
  searching = false;
  tx = { x: Math.min(Math.max(x, -500), 500), z: Math.min(Math.max(z, -500), 500) };
  if (!keep) { cutWindow(); result = null; colours.fill(0); ground.paint(colours, corner.x, corner.z); }
  ground.place(tx.x, tx.z, agl());
  void update(full);
}

function build(lat: number, lon: number, site: Site | null): Promise<Ground> {
  return new Promise((ok, no) => {
    builder.onmessage = (e: MessageEvent<Ground | { error: string }>) => { if ("error" in e.data) no(new Error(e.data.error)); else ok(e.data); };
    builder.postMessage({ base, lat, lon, site } satisfies Ask);
  });
}

async function descend(): Promise<void> {
  if (!pin || moving) return;
  const { lat, lon, name, site } = pin;
  status(site ? "Reading the measured terrain…" : "Reading the height of this place…");
  const job = build(lat, lon, site);
  job.catch(() => undefined);
  $("go").setAttribute("disabled", "");
  await flyTo(lat, lon, 2.2, 1700);
  try {
    moving = true;
    terrain = await job;
  } catch (error) {
    console.error(error);
    status("The height data did not load. Check your connection and try again.");
    $("go").removeAttribute("disabled");
    moving = false;
    await flyTo(lat, lon, 40, 900);
    return;
  }
  $("go").removeAttribute("disabled");
  $("fade").classList.add("on");
  await new Promise((done) => setTimeout(done, calm ? 0 : 450));
  status("");
  mode = "ground";
  document.body.dataset.mode = mode;
  history.replaceState(null, "", `#${lat.toFixed(4)},${lon.toFixed(4)}`);
  $("placeName").textContent = name;
  $("placeSpot").textContent = `${spotText(lat, lon)} · height ${terrain.level.toFixed(0)} m`;
  $("placeSpot").title = "Height compared with the mean radius of the Moon, 1737.4 km";
  $("origin").className = site ? "origin real" : "origin";
  $("origin").innerHTML = site
    ? "<b>Measured terrain.</b> Real heights every 5 m, joined smoothly. Rocks and craters smaller than that are missing."
    : "<b>Simulated detail.</b> The large shape is real, with one height every 118 m. Smaller hills and craters are simulated.";
  $("bestNote").textContent = "Tests 196 positions inside the square.";
  ground.show(terrain, innerWidth > 760);
  resize();
  ground.controls.enabled = true;
  place(0, 0, true);
  sendWave();
  $("fade").classList.remove("on");
  const camera = ground.camera.position;
  await animate(1800, (t) => {
    const d = 1300 - 760 * t, a = 1.35 - 0.62 * t, turn = 0.5 * t + 0.15;
    camera.set(Math.sin(turn) * Math.cos(a) * d, Math.sin(a) * d, Math.cos(turn) * Math.cos(a) * d);
  });
  moving = false;
}

async function ascend(): Promise<void> {
  if (moving) return;
  moving = true;
  searching = false;
  ticket++;
  ground.controls.enabled = false;
  status("");
  $("fade").classList.add("on");
  await new Promise((done) => setTimeout(done, calm ? 0 : 450));
  mode = "moon";
  document.body.dataset.mode = mode;
  history.replaceState(null, "", location.pathname);
  resize();
  $("fade").classList.remove("on");
  await flyTo(globe.lat, globe.lon, 60, 1400);
}

async function search(): Promise<void> {
  if (searching) { searching = false; return; }
  const button = $<HTMLButtonElement>("best");
  const atCorner = corner, atBand = band;
  searching = true;
  ticket++;
  status("");
  button.textContent = "Stop";
  const live = () => searching && corner === atCorner && band === atBand && mode === "ground";
  try {
    const best = await findBest(windowHeight.slice(), agl(), limitLoss(), [`prior_${band}`, `raynet_${band}`],
      (done, total) => { if (live()) $("bestNote").textContent = `Tested ${done} of ${total}`; }, () => !live());
    if (best) {
      place(corner.x + best.col, corner.z + best.row, true, true);
      sendWave();
      $("bestNote").textContent = best.share > 0.995
        ? "Several positions may cover the whole square. Move “Weakest usable signal” to the right for a harder test."
        : `Best tested position: ${(100 * best.share).toFixed(0)}% with a ${agl().toFixed(1)} m antenna.`;
    } else if (mode === "ground") {
      $("bestNote").textContent = "Search stopped.";
      if (corner === atCorner) void update(true);
    }
  } catch (error) { fail(error); }
  searching = false;
  button.textContent = "Find the best position";
}

// ---------- input ----------

function pointer(e: { clientX: number; clientY: number }): [number, number] {
  const box = view.getBoundingClientRect();
  return [((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2];
}

const fingers = new Map<number, { x: number; y: number }>();
let travel = 0, pinch = 0, glide = { lat: 0, lon: 0 };

function turnGlobe(dx: number, dy: number): void {
  const k = globe.degreesPerPixel(view.clientHeight);
  glide = { lat: dy * k, lon: (-dx * k) / Math.max(Math.cos((globe.lat * Math.PI) / 180), 0.15) };
  globe.lat = Math.min(Math.max(globe.lat + glide.lat, -89.5), 89.5);
  globe.lon = wrap(globe.lon + glide.lon);
  touch();
}

function zoomGlobe(factor: number): void {
  globe.altitude = Math.min(Math.max(globe.altitude * factor, 2.5), 420);
  globe.spin = false;
  touch();
}

view.addEventListener("pointerdown", (e) => {
  if ((e.target as HTMLElement).closest("button, .card")) return;
  fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  travel = fingers.size > 1 ? 99 : 0;
  pinch = 0;
  globe.spin = false;
  glide = { lat: 0, lon: 0 };
  if (mode === "moon") view.setPointerCapture(e.pointerId);
});
view.addEventListener("pointermove", (e) => {
  const old = fingers.get(e.pointerId);
  if (!old) return;
  const dx = e.clientX - old.x, dy = e.clientY - old.y;
  travel += Math.hypot(dx, dy);
  old.x = e.clientX; old.y = e.clientY;
  if (mode !== "moon" || moving) return;
  if (fingers.size === 2) {
    const [a, b] = [...fingers.values()], d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch) zoomGlobe(pinch / d);
    pinch = d;
  } else if (travel > 4) turnGlobe(dx, dy);
});
const lift = (e: PointerEvent) => {
  if (!fingers.delete(e.pointerId) || e.type === "pointercancel" || travel > 5 || moving) return;
  if (mode === "moon") {
    const p = globe.pick(...pointer(e));
    if (p) setPin(p.lat, p.lon);
    else { pin = null; $("pin").hidden = true; }
    touch();
  } else {
    const p = ground.pick(...pointer(e));
    if (p) { place(p.x, p.z, true); sendWave(); follow(); }
  }
};
addEventListener("pointerup", lift);
addEventListener("pointercancel", lift);
view.addEventListener("wheel", (e) => {
  if (mode !== "moon") return;
  e.preventDefault();
  if (!moving) zoomGlobe(Math.exp(Math.min(Math.max(e.deltaY, -120), 120) * 0.0016));
}, { passive: false });
view.addEventListener("dblclick", () => { if (mode === "moon" && pin) void descend(); });
view.addEventListener("keydown", (e) => {
  if (e.target !== view || moving) return;
  const arrow = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[e.key];
  if (mode === "moon") {
    if (arrow) { globe.spin = false; turnGlobe(-arrow[0] * 60, -arrow[1] * 60); glide = { lat: 0, lon: 0 }; }
    else if (e.key === "+" || e.key === "=") zoomGlobe(0.8);
    else if (e.key === "-") zoomGlobe(1.25);
    else if (e.key === "Enter" && pin) void descend();
    else if (e.key === "Enter") setPin(globe.lat, globe.lon);
    else return;
  } else if (arrow) {
    const k = e.shiftKey ? 20 : 4;
    place(tx.x + arrow[0] * k, tx.z + arrow[1] * k, false);
    follow();
    later();
  } else if (e.key === "Escape") void ascend();
  else return;
  e.preventDefault();
});

function later(): void {
  const mine = ticket;
  clearTimeout(timer);
  timer = window.setTimeout(() => { if (mine === ticket) void update(true); }, 350);
}

$("go").addEventListener("click", () => { void descend(); });
$("back").addEventListener("click", () => { void ascend(); });
$("best").addEventListener("click", () => { void search(); });
$("limit").addEventListener("input", () => { searching = false; paint(); });
$("height").addEventListener("input", () => {
  searching = false;
  ground.place(tx.x, tx.z, agl());
  $("heightOut").textContent = `${agl().toFixed(1)} m`;
  void update(false);
  later();
});
$("band").addEventListener("change", (e) => {
  searching = false;
  band = (e.target as HTMLInputElement).value as Band;
  void update(true);
});
$("search").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $<HTMLInputElement>("query").value.trim();
  const numbers = text.match(/^(-?\d+(?:\.\d+)?)\s*[,; ]\s*(-?\d+(?:\.\d+)?)$/);
  const named = labels.find((l) => text && l.button.textContent!.toLowerCase().includes(text.toLowerCase()));
  if (numbers && Math.abs(Number(numbers[1])) <= 90) void visit("", Number(numbers[1]), wrap(Number(numbers[2])));
  else if (named) void visit(named.button.textContent!, named.lat, named.lon);
  else { $("searchNote").textContent = "Not found. Try a name from the list, or latitude and longitude like 26.1, 3.6."; return; }
  $("searchNote").textContent = "Drag to turn. Scroll to zoom. Click to pick.";
});
onProgress(({ model, done, total }) => {
  if (mode !== "ground" || model !== `raynet_${band}`) return;
  status(total && done >= total ? "RayNet is working…"
    : `Downloading RayNet, ${(done / 1e6).toFixed(0)}${total ? ` of ${(total / 1e6).toFixed(0)}` : ""} MB`);
});

// ---------- drawing ----------

function resize(): void {
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(view.clientWidth, view.clientHeight, false);
  touch();
}

let last = 0;
function loop(now: number): void {
  requestAnimationFrame(loop);
  const dt = Math.min(now - last, 60);
  last = now;
  const w = view.clientWidth, h = view.clientHeight;
  if (!w || !h) return;
  if (mode === "moon") {
    if (globe.spin && !calm) { globe.lon = wrap(globe.lon - dt * 0.0022); touch(); }
    if (!fingers.size && !moving && Math.hypot(glide.lat, glide.lon) > globe.degreesPerPixel(h) * 0.2) {
      glide.lat *= 0.92; glide.lon *= 0.92;
      globe.lat = Math.min(Math.max(globe.lat + glide.lat, -89.5), 89.5);
      globe.lon = wrap(globe.lon + glide.lon);
      touch();
    }
    if (!dirty) return;
    dirty = false;
    // on a wide screen the Moon stands right of the text
    if (w > 760) globe.camera.setViewOffset(w, h, -w * 0.12 * Math.min(globe.altitude / 200, 1), 0, w, h);
    else globe.camera.clearViewOffset();
    globe.update(w, h);
    renderer.render(globe.scene, globe.camera);
    putLabels();
    document.body.classList.toggle("close", globe.altitude < 170);
  } else {
    ground.update(w, h);
    renderer.render(ground.scene, ground.camera);
  }
}

async function start(): Promise<void> {
  new ResizeObserver(resize).observe(view);
  resize();
  if (innerWidth <= 760) globe.altitude = 420;
  const bar = $<HTMLCanvasElement>("bar").getContext("2d")!;
  for (let i = 0; i < 256; i++) { bar.fillStyle = `rgb(${signalColour(i / 255).join(" ")})`; bar.fillRect(i, 0, 1, 1); }
  requestAnimationFrame(loop);
  sites = await (await fetch("moon/sites.json")).json();
  for (const s of sites) addLabel(s.name, s.lat, s.lon, true);
  for (const [name, lat, lon] of PLACES) addLabel(name, lat, lon, false);
  touch();
  const hash = location.hash.match(/^#(-?[\d.]+),(-?[\d.]+)$/);
  if (hash && Math.abs(Number(hash[1])) <= 90) { setPin(Number(hash[1]), Number(hash[2])); await descend(); }
}

start().catch(fail);
