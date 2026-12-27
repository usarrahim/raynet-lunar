// UI wiring. State in one object; every change ends in draw().
import { errorColour, signalColour } from "./colour";
import { predict, type Result } from "./model";
import { findBest } from "./sites";
import {
  SIZE, coveredShare, decodeHeight, decodeTruth, groundAt, hillshade, score,
  type Band, type Spot, type TerrainInfo, type Truth,
} from "./terrain";

const TX_DBM = 20;
const MIN_LOSS = 60; // strongest colour
const ERROR_DB = 15;
const BEST_NOTE = "Tests 196 positions with the physics model, then checks the best 8 with RayNet.";
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("canvas");
const map = $("map");

interface Loaded { info: TerrainInfo; height: Float32Array; shade: Float32Array }
type View = "cover" | "truth" | "error";

const loaded = new Map<string, Loaded>();
let models: string[] = [];
let terrain: Loaded;
let tx = { row: 128, col: 128 };
let spot: Spot | null = null; // set when the TX is exactly on a ray-traced position
let truth: Truth | null = null;
let result: (Result & { model: string }) | null = null;
let band: Band = "58";
let view: View = "cover";
let ticket = 0; // the newest request; older answers are dropped
let searching = false;
let timer = 0;

const limitLoss = () => TX_DBM - Number($<HTMLInputElement>("limit").value);
const agl = () => spot?.agl ?? Number($<HTMLInputElement>("height").value);
const zTx = () => spot?.z ?? groundAt(terrain.height, tx.row, tx.col) + agl();
const percent = (x: number) => `${(100 * x).toFixed(0)}%`;

async function bytes(path: string): Promise<Uint16Array> {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`${path}: ${answer.status}`);
  return new Uint16Array(await answer.arrayBuffer());
}

async function load(info: TerrainInfo): Promise<Loaded> {
  let item = loaded.get(info.id);
  if (!item) {
    const height = decodeHeight(await bytes(`terrains/${info.id}/height.u16`), info.min, info.max);
    item = { info, height, shade: hillshade(height) };
    loaded.set(info.id, item);
  }
  return item;
}

// ---------- drawing ----------

function paint(target: HTMLCanvasElement, colour: (i: number) => [number, number, number]): void {
  target.width = target.height = SIZE;
  const ctx = target.getContext("2d")!;
  const image = ctx.createImageData(SIZE, SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) {
    const [r, g, b] = colour(i);
    image.data.set([r, g, b, 255], i * 4);
  }
  ctx.putImageData(image, 0, 0);
}

const buffer = document.createElement("canvas");

function pixel(i: number): [number, number, number] {
  const light = terrain.shade[i];
  const grey = 30 + 190 * light;
  const ground: [number, number, number] = [grey, grey * 0.99, grey * 0.97];
  const shaded = (c: [number, number, number]) => c.map((v) => v * (0.42 + 0.72 * light)) as [number, number, number];
  if (!result) return ground;
  if (view === "error" && truth) {
    return truth.valid[i] ? errorColour((result.pl[i] - truth.pl[i]) / ERROR_DB) : ground;
  }
  const useTruth = view === "truth" && truth;
  if (useTruth && !truth!.valid[i]) return ground;
  const loss = useTruth ? truth!.pl[i] : result.pl[i];
  const limit = limitLoss();
  return loss <= limit ? shaded(signalColour((limit - loss) / (limit - MIN_LOSS))) : ground;
}

function draw(): void {
  if (!terrain) return;
  paint(buffer, pixel);
  const px = Math.round(canvas.clientWidth * devicePixelRatio) || SIZE;
  canvas.width = canvas.height = px;
  const ctx = canvas.getContext("2d")!;
  const k = px / SIZE;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(buffer, 0, 0, px, px);
  const at = (p: { row: number; col: number }): [number, number] => [(p.col + 0.5) * k, (p.row + 0.5) * k];
  const u = devicePixelRatio;
  for (const s of terrain.info.spots) {
    ctx.beginPath();
    ctx.arc(...at(s), 7 * u, 0, 7);
    ctx.lineWidth = 4 * u; ctx.strokeStyle = "#0009"; ctx.stroke();
    ctx.lineWidth = 2 * u; ctx.strokeStyle = "#fff"; ctx.stroke();
  }
  const [x, y] = at(tx);
  ctx.beginPath(); ctx.arc(x, y, 5.5 * u, 0, 7);
  ctx.fillStyle = "#fff"; ctx.fill();
  ctx.lineWidth = 2.5 * u; ctx.strokeStyle = "#14171b"; ctx.stroke();
  words();
}

function words(): void {
  const dbm = Number($<HTMLInputElement>("limit").value);
  $("limitOut").textContent = `${dbm} dBm`;
  $("heightOut").textContent = `${agl().toFixed(1)} m`;
  const hasTruth = truth !== null;
  for (const input of document.querySelectorAll<HTMLInputElement>("input[name=view]")) {
    input.disabled = input.value !== "cover" && !hasTruth;
    input.checked = input.value === view;
  }
  const ticks = view === "error"
    ? [`${ERROR_DB} dB too strong`, "right", `${ERROR_DB} dB too weak`]
    : [`${dbm} dBm`, `${Math.round((dbm + TX_DBM - MIN_LOSS) / 2)}`, `${TX_DBM - MIN_LOSS} dBm`];
  $("ticks").replaceChildren(...ticks.map((t) => Object.assign(document.createElement("span"), { textContent: t })));
  const bar = $<HTMLCanvasElement>("bar").getContext("2d")!;
  for (let i = 0; i < 256; i++) {
    bar.fillStyle = `rgb(${(view === "error" ? errorColour(i / 127.5 - 1) : signalColour(i / 255)).join(" ")})`;
    bar.fillRect(i, 0, 1, 1);
  }
  if (!result) return;
  $("share").textContent = percent(coveredShare(result.pl, limitLoss()));
  const neural = result.model.startsWith("raynet");
  $("source").textContent = neural
    ? `Predicted by RayNet in ${(result.ms / 1000).toFixed(2)} s on your device.`
    : models.includes(`raynet_${band}`)
      ? "Quick physics estimate. RayNet runs when you stop moving."
      : "Physics estimate only. RayNet is not available for this frequency yet.";
  if (truth) {
    const s = score(result.pl, truth, limitLoss());
    $("viewHint").textContent =
      `Compared with ray tracing: ${s.rmse.toFixed(1)} dB error (RMSE), usable or not is right on ${(100 * s.agree).toFixed(1)}% of the checked pixels.`;
  } else {
    $("viewHint").textContent = "Click a small ring on the map to compare with ray tracing.";
  }
}

// ---------- prediction ----------

function fail(error: unknown): void {
  console.error(error);
  $("status").textContent = "The model could not run. Reload the page to try again.";
}

/** Physics now. RayNet too when `full`. */
async function update(full: boolean): Promise<void> {
  const mine = ++ticket;
  clearTimeout(timer);
  const place: [number, number, number] = [tx.row, tx.col, zTx()];
  const { height } = terrain;
  const show = async (model: string): Promise<boolean> => {
    const answer = await predict(model, height, place);
    if (mine !== ticket) return false;
    result = { ...answer, model };
    draw();
    return true;
  };
  try {
    if (!(await show(`prior_${band}`)) || !models.includes(`raynet_${band}`)) return;
    if (!full) return;
    $("status").textContent = "RayNet is working…";
    if (await show(`raynet_${band}`)) $("status").textContent = "";
  } catch (error) {
    if (mine === ticket) fail(error);
  }
}

async function loadTruth(): Promise<void> {
  const wanted = spot, wantedBand = band;
  if (!wanted) { truth = null; view = "cover"; return; }
  const raw = await bytes(`terrains/${terrain.info.id}/${wanted.id}_${wantedBand}.u16`);
  if (spot === wanted && band === wantedBand) truth = decodeTruth(raw);
}

function place(row: number, col: number, full: boolean, onSpot: Spot | null = null): void {
  searching = false;
  spot = onSpot;
  tx = onSpot ?? { row: Math.min(Math.max(row, 0), SIZE - 1), col: Math.min(Math.max(col, 0), SIZE - 1) };
  truth = null;
  if (onSpot) {
    $<HTMLInputElement>("height").value = String(onSpot.agl);
    loadTruth().then(draw, fail);
  } else view = "cover";
  $("status").textContent = "";
  void update(full);
}

async function choose(info: TerrainInfo): Promise<void> {
  const next = await load(info);
  terrain = next;
  result = null;
  if (!searching) $("bestNote").textContent = BEST_NOTE;
  for (const b of $("terrains").children) b.setAttribute("aria-pressed", String((b as HTMLElement).dataset.id === info.id));
  place(0, 0, true, info.spots[0]);
}

// ---------- input ----------

function where(event: PointerEvent): { row: number; col: number } {
  const box = canvas.getBoundingClientRect();
  return {
    row: ((event.clientY - box.top) / box.height) * SIZE - 0.5,
    col: ((event.clientX - box.left) / box.width) * SIZE - 0.5,
  };
}

function near(p: { row: number; col: number }): Spot | null {
  const reach = (12 / canvas.clientWidth) * SIZE;
  return terrain.info.spots.find((s) => Math.hypot(s.row - p.row, s.col - p.col) < reach) ?? null;
}

let busy = false;
function wire(): void {
  map.addEventListener("pointerdown", (e) => {
    map.setPointerCapture(e.pointerId);
    const p = where(e);
    place(p.row, p.col, false, near(p));
  });
  map.addEventListener("pointermove", async (e) => {
    const p = where(e);
    read(p);
    if (!map.hasPointerCapture(e.pointerId) || busy || near(p) === spot && spot) return;
    if (Math.hypot(p.row - tx.row, p.col - tx.col) < 0.5) return;
    busy = true; // at most one physics run per frame
    place(p.row, p.col, false);
    requestAnimationFrame(() => { busy = false; });
  });
  map.addEventListener("pointerup", (e) => {
    const p = where(e);
    if (!spot) place(p.row, p.col, true, near(p));
    else void update(true);
  });
  map.addEventListener("pointerleave", () => { $("readout").textContent = ""; });
  map.addEventListener("keydown", (e) => {
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
    if (!step) return;
    e.preventDefault();
    const k = e.shiftKey ? 10 : 1;
    place(tx.row + step[0] * k, tx.col + step[1] * k, false);
    later();
  });
  $("limit").addEventListener("input", () => { searching = false; draw(); });
  $("height").addEventListener("input", () => {
    const { row, col } = tx;
    place(row, col, false);
    later();
  });
  $("band").addEventListener("change", (e) => {
    searching = false;
    band = (e.target as HTMLInputElement).value as Band;
    $("bestNote").textContent = BEST_NOTE;
    truth = null;
    loadTruth().then(draw, fail);
    void update(true);
  });
  $("view").addEventListener("change", (e) => { view = (e.target as HTMLInputElement).value as View; draw(); });
  $("best").addEventListener("click", search);
  new ResizeObserver(draw).observe(map);
}

/** Run RayNet once the user stops changing things. */
function later(): void {
  const mine = ticket;
  clearTimeout(timer);
  timer = window.setTimeout(() => { if (mine === ticket) void update(true); }, 350);
}

function read(p: { row: number; col: number }): void {
  const r = Math.round(p.row), c = Math.round(p.col);
  if (!result || r < 0 || c < 0 || r >= SIZE || c >= SIZE) { $("readout").textContent = ""; return; }
  const i = r * SIZE + c;
  const metres = Math.hypot(p.row - tx.row, p.col - tx.col);
  $("readout").textContent =
    `${metres.toFixed(0)} m from the transmitter · signal ${(TX_DBM - result.pl[i]).toFixed(0)} dBm · ` +
    `ground ${terrain.height[i].toFixed(1)} m · ${result.los[i] > 0.5 ? "direct line of sight" : "behind a hill"}`;
}

async function search(): Promise<void> {
  const button = $<HTMLButtonElement>("best");
  if (searching) { searching = false; return; }
  searching = true;
  ticket++;
  $("status").textContent = "";
  const from = terrain, atBand = band, height = agl();
  button.textContent = "Stop";
  const second = models.includes(`raynet_${band}`) ? `raynet_${band}` : `prior_${band}`;
  try {
    const best = await findBest(
      terrain.height, height, limitLoss(), [`prior_${band}`, second],
      (done, total) => { $("bestNote").textContent = `Tested ${done} of ${total}`; },
      () => !searching || terrain !== from || band !== atBand,
    );
    if (best) {
      $<HTMLInputElement>("height").value = String(height);
      place(best.row, best.col, true);
      $("bestNote").textContent = best.share > 0.995
        ? "Several positions may cover the whole terrain. Move “Weakest usable signal” to the right for a harder test."
        : `Best tested position: ${percent(best.share)} coverage with a ${height.toFixed(1)} m antenna.`;
    } else {
      $("bestNote").textContent = "Search stopped.";
      if (terrain === from && band === atBand) void update(true);
    }
  } catch (error) { fail(error); }
  searching = false;
  button.textContent = "Find the best position";
}

async function results(): Promise<void> {
  const rows: { name: string; note: string; "58": number | null; "415": number | null }[] =
    await (await fetch("results.json")).json();
  const worst = Math.max(...rows.flatMap((r) => [r["58"] ?? 0, r["415"] ?? 0]));
  for (const row of rows) {
    const tr = $("table").querySelector("tbody")!.insertRow();
    if (row.name === "RayNet") tr.className = "own";
    const first = tr.insertCell();
    first.append(row.name, Object.assign(document.createElement("small"), { textContent: row.note }));
    for (const key of ["58", "415"] as const) {
      const cell = tr.insertCell();
      const value = row[key];
      cell.className = "num";
      cell.append(value === null ? "TBD" : `${value.toFixed(2)} dB`);
      if (value !== null) {
        const line = document.createElement("i");
        line.style.width = `${(100 * value) / worst}%`;
        cell.append(line);
      }
    }
  }
}

async function start(): Promise<void> {
  models = await (await fetch("models/index.json")).json();
  const list: TerrainInfo[] = await (await fetch("terrains/index.json")).json();
  $("status").textContent = "Loading the terrain…";
  list.forEach((info, i) => {
    const button = document.createElement("button");
    button.dataset.id = info.id;
    button.ariaLabel = `Terrain ${i + 1}, ${(info.max - info.min).toFixed(0)} m between lowest and highest point`;
    button.title = button.ariaLabel;
    const thumb = document.createElement("canvas");
    button.append(thumb);
    button.addEventListener("click", () => { choose(info).catch(fail); });
    $("terrains").append(button);
    load(info).then(({ shade }) => paint(thumb, (k) => { const g = 30 + 190 * shade[k]; return [g, g, g]; }), fail);
  });
  wire();
  await choose(list[7]); // a hilly terrain with a typical error
}

start().catch(fail);
results().catch(console.error);
