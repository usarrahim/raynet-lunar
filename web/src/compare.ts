// RayNet and ray tracing on the same ground, with a line to slide between them.
import { BlockView } from "./block-view";
import { errorColour } from "./colour";
import { onProgress, predict, type Result } from "./model";
import { SIZE, score, type Band, type Spot, type TerrainInfo, type Truth } from "./terrain";
import { $, ERROR_DB, MIN_LOSS, TX_DBM, calm, drawBar, loadTerrain, loadTruth, picture, signalAt, smooth, terrainList, ticks, type Loaded } from "./ui";

const UNKNOWN: [number, number, number] = [38, 40, 46]; // no ray-tracing result here
const area = $("view"), split = $("split"), tip = $("tip");
const block = new BlockView($<HTMLCanvasElement>("canvas"), area);
const cache = new Map<string, Promise<Loaded>>();
let terrain: Loaded | null = null;
let spot: Spot;
let truth: Truth | null = null;
let result: Result | null = null;
let band: Band = "58";
let show: "split" | "error" = "split";
let line = calm ? 0.5 : 0.98;
let ticket = 0, touched = false;

const get = (info: TerrainInfo): Promise<Loaded> => {
  let item = cache.get(info.id);
  if (!item) {
    item = loadTerrain(info);
    item.catch(() => cache.delete(info.id));
    cache.set(info.id, item);
  }
  return item;
};
const limitLoss = () => TX_DBM - Number($<HTMLInputElement>("limit").value);
const status = (text: string) => { $("status").textContent = text; };

function setLine(x: number): void {
  line = Math.min(Math.max(x, 0.02), 0.98);
  split.style.left = `${100 * line}%`;
  split.ariaValueNow = String(Math.round(100 * line));
}

function paint(): void {
  const limit = limitLoss(), dbm = TX_DBM - limit;
  $("limitOut").textContent = `${dbm} dBm`;
  drawBar($<HTMLCanvasElement>("bar"), show === "error" ? "error" : "signal");
  ticks($("ticks"), show === "error" ? [`${ERROR_DB} dB too strong`, "right", `${ERROR_DB} dB too weak`]
    : [`${dbm} dBm`, `${Math.round((dbm + TX_DBM - MIN_LOSS) / 2)}`, `${TX_DBM - MIN_LOSS} dBm`]);
  split.hidden = show === "error" || !result;
  const r = result, t = truth;
  if (r && t) {
    const s = score(r.pl, t, limit);
    $("rmse").textContent = `${s.rmse.toFixed(1)} dB`;
    $("agree").textContent = `${(100 * s.agree).toFixed(1)}%`;
    $("source").textContent = `Predicted by RayNet in ${(r.ms / 1000).toFixed(2)} s on your device.`;
    const unknown = t.valid.reduce((n, v) => n + (v ? 0 : 1), 0) / t.valid.length;
    $("missing").textContent = unknown > 0.0005
      ? `The dark areas (${unknown < 0.01 ? "under 1" : (100 * unknown).toFixed(0)}% of the map) have no ray-tracing result, so nobody can check them.` : "";
  } else { $("rmse").textContent = $("agree").textContent = "–"; $("source").textContent = ""; }
  if (show === "error" && r && t) {
    block.paint("b", picture((i) => (t.valid[i] ? errorColour((r.pl[i] - t.pl[i]) / ERROR_DB) : UNKNOWN)));
    return;
  }
  block.paint("a", picture((i) => (r ? signalAt(r.pl[i], limit) : null)));
  block.paint("b", picture((i) => (r && t ? (t.valid[i] ? signalAt(t.pl[i], limit) : UNKNOWN) : null)));
}

async function update(): Promise<void> {
  if (!terrain) return;
  const mine = ++ticket, { info, height } = terrain;
  result = null;
  truth = null;
  block.place(spot.row, spot.col, spot.agl);
  for (const b of $("rings").children) (b as HTMLElement).hidden = (b as HTMLElement).dataset.id === spot.id;
  paint();
  status("RayNet is working…");
  try {
    const [t, r] = await Promise.all([loadTruth(info, spot, band), predict(`raynet_${band}`, height, [spot.row, spot.col, spot.z])]);
    if (mine !== ticket) return;
    truth = t;
    result = r;
    status("");
    paint();
    if (!touched && !calm) { touched = true; void smooth(1800, (k) => setLine(0.98 - 0.48 * k)); }
  } catch (error) {
    console.error(error);
    if (mine === ticket) status("The model could not run. Reload the page to try again.");
  }
}

async function choose(info: TerrainInfo): Promise<void> {
  const mine = ++ticket;
  for (const b of $("terrains").children) b.setAttribute("aria-pressed", String((b as HTMLElement).dataset.id === info.id));
  const next = await get(info);
  if (mine !== ticket) return;
  terrain = next;
  spot = info.spots[0];
  block.show(next.height, next.light);
  $("rings").replaceChildren(...info.spots.map((s, i) => {
    const button = document.createElement("button");
    button.dataset.id = s.id;
    button.title = button.ariaLabel = `Transmitter position ${i + 1}`;
    button.addEventListener("click", () => { spot = s; void update(); });
    return button;
  }));
  await update();
}

function thumb(info: TerrainInfo, i: number): HTMLButtonElement {
  const button = document.createElement("button"), c = document.createElement("canvas");
  button.dataset.id = info.id;
  button.title = button.ariaLabel = `Terrain ${i + 1}, ${(info.max - info.min).toFixed(0)} m between lowest and highest point`;
  button.append(c, Object.assign(document.createElement("span"), { textContent: `${(info.max - info.min).toFixed(0)} m` }));
  button.addEventListener("click", () => { choose(info).catch(console.error); });
  get(info).then(({ light }) => {
    c.width = c.height = SIZE;
    const ctx = c.getContext("2d")!, image = ctx.createImageData(SIZE, SIZE);
    light.forEach((v, k) => image.data.set([219 * v, 215 * v, 209 * v, 255], k * 4));
    ctx.putImageData(image, 0, 0);
  }, console.error);
  return button;
}

// ---------- input ----------

split.addEventListener("pointerdown", (e) => { e.stopPropagation(); touched = true; split.setPointerCapture(e.pointerId); });
split.addEventListener("pointermove", (e) => {
  if (!split.hasPointerCapture(e.pointerId)) return;
  const box = area.getBoundingClientRect();
  setLine((e.clientX - box.left) / box.width);
});
split.addEventListener("keydown", (e) => {
  const step = { ArrowLeft: -0.02, ArrowRight: 0.02 }[e.key];
  if (step) { e.preventDefault(); touched = true; setLine(line + step); }
});
area.addEventListener("pointermove", (e) => {
  tip.hidden = true;
  if (e.buttons || e.pointerType === "touch" || !result || !truth || split.contains(e.target as Node)) return;
  const box = area.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
  const p = block.pick(x / box.width, y / box.height);
  if (!p) return;
  const i = Math.round(p.row) * SIZE + Math.round(p.col);
  tip.textContent = `RayNet ${(TX_DBM - result.pl[i]).toFixed(0)} dBm\nRay tracing ${truth.valid[i] ? `${(TX_DBM - truth.pl[i]).toFixed(0)} dBm` : "no result"}`;
  tip.style.transform = `translate(${Math.min(x + 16, box.width - 170)}px, ${Math.min(y + 16, box.height - 70)}px)`;
  tip.hidden = false;
});
area.addEventListener("pointerleave", () => { tip.hidden = true; });
$("limit").addEventListener("input", paint);
$("band").addEventListener("change", (e) => { band = (e.target as HTMLInputElement).value as Band; void update(); });
$("show").addEventListener("change", (e) => { show = (e.target as HTMLInputElement).value as typeof show; paint(); });
onProgress(({ model, done, total }) => {
  if (model === `raynet_${band}`) status(total && done >= total ? "RayNet is working…" : `Downloading RayNet, ${(done / 1e6).toFixed(0)}${total ? ` of ${(total / 1e6).toFixed(0)}` : ""} MB`);
});

function loop(): void {
  requestAnimationFrame(loop);
  if (show === "error") block.mix("fade", 1); else block.mix("split", line);
  block.render();
  if (!terrain) return;
  const w = area.clientWidth, h = area.clientHeight;
  terrain.info.spots.forEach((s, i) => {
    const button = $("rings").children[i] as HTMLElement | undefined, p = block.project(s.row, s.col);
    if (button) button.style.transform = `translate(${(p.x * w).toFixed(1)}px, ${(p.y * h).toFixed(1)}px)`;
  });
}

async function start(): Promise<void> {
  if (location.hash === "#how" || location.hash === "#results") { location.replace(`how.html${location.hash}`); return; } // old links
  setLine(line);
  block.look(0.55);
  requestAnimationFrame(loop);
  const list = await terrainList();
  $("terrains").append(...list.map(thumb));
  await choose(list.find((t) => t.id === "02704") ?? list[0]); // hilly, with a typical error
}

start().catch((error) => { console.error(error); status("The terrain did not load. Reload the page to try again."); });
