// The method, step by step on one validation map. Every picture is computed here, none is drawn by hand.
import { BlockView } from "./block-view";
import { errorColour } from "./colour";
import { predict } from "./model";
import { SIZE, score } from "./terrain";
import { hidden } from "./shadow";
import { $, ERROR_DB, MIN_LOSS, TX_DBM, calm, drawBar, loadTerrain, loadTruth, picture, signalAt, smooth, terrainList, ticks } from "./ui";

const LIMIT = 120; // loss of the weakest usable signal, -100 dBm
const FREQUENCY = 5.775e9;
const SHADOW: [number, number, number] = [74, 62, 122];
const block = new BlockView($<HTMLCanvasElement>("canvas"), $("view"));
block.controls.enabled = false; // the page scrolls here
const pages = new Map<string, Uint8Array>();
let step = "ground", shown = "", turn = 0.35, run = 0;

/** Show the picture of the current step when it is ready. */
function turnTo(): void {
  const next = pages.get(step);
  $("status").textContent = next ? "" : "RayNet is working on this map…";
  if (!next || shown === step) return;
  shown = step;
  block.turnPage(next);
  const mine = ++run, beam = step === "shadow";
  block.mix(beam ? "beam" : "fade", 0);
  void smooth(beam ? 3600 : 900, (t) => { if (mine === run) block.mix(beam ? "beam" : "fade", beam ? t * 2 * Math.PI + 0.001 : t); });
}

/** Find the step that the reader has reached. */
function follow(): void {
  const line = innerHeight * (innerWidth > 760 ? 0.55 : 0.75);
  let now = "ground";
  for (const s of document.querySelectorAll<HTMLElement>("[data-step]")) if (s.getBoundingClientRect().top < line) now = s.dataset.step!;
  if (now !== step) { step = now; turnTo(); }
}

function legends(): void {
  for (const box of document.querySelectorAll<HTMLElement>("[data-scale]")) {
    const kind = box.dataset.scale!, bar = document.createElement("canvas"), text = document.createElement("div");
    bar.width = 256; bar.height = 1;
    text.className = "ticks";
    drawBar(bar, kind === "signal" ? "signal" : "error");
    ticks(text, kind === "signal" ? [`${TX_DBM - LIMIT} dBm`, "signal", `${TX_DBM - MIN_LOSS} dBm`]
      : kind === "fix" ? [`${ERROR_DB} dB stronger`, "no change", `${ERROR_DB} dB weaker`]
      : [`${ERROR_DB} dB too strong`, "right", `${ERROR_DB} dB too weak`]);
    box.append(bar, text);
  }
}

async function results(): Promise<void> {
  const rows: { name: string; note: string; "58": number; "415": number }[] = await (await fetch("results.json")).json();
  const worst = Math.max(...rows.flatMap((r) => [r["58"], r["415"]]));
  const physics = rows.find((r) => r.name === "Physics only"), own = rows.find((r) => r.name === "RayNet");
  if (physics && own) {
    const less = Math.floor(100 * Math.min(1 - own["58"] / physics["58"], 1 - own["415"] / physics["415"]));
    $("headline").textContent = `${less}% less error than physics alone`;
  }
  for (const row of rows) {
    const tr = $("table").querySelector("tbody")!.insertRow();
    if (row.name === "RayNet") tr.className = "own";
    tr.insertCell().append(row.name, Object.assign(document.createElement("small"), { textContent: row.note.replace("runs on this page", "runs on this site") }));
    for (const key of ["58", "415"] as const) {
      const cell = tr.insertCell(), bar = document.createElement("i");
      bar.style.width = `${(100 * row[key]) / worst}%`;
      cell.append(`${row[key].toFixed(2)} dB`, bar);
    }
  }
}

function loop(): void {
  requestAnimationFrame(loop);
  if ($("view").getBoundingClientRect().bottom < 0) return;
  if (!calm) turn += 0.0007;
  block.shift = innerWidth > 760 ? 0.36 : 0;
  block.look(turn, 0.72);
  block.render();
}

async function start(): Promise<void> {
  legends();
  const info = (await terrainList()).find((t) => t.id === "02704")!;
  const { height, light } = await loadTerrain(info), spot = info.spots[0];
  block.show(height, light);
  block.place(spot.row, spot.col, spot.agl);
  requestAnimationFrame(loop);
  const dark = hidden(height, spot.row, spot.col, spot.z);
  pages.set("ground", picture(() => null));
  pages.set("distance", picture((i) => {
    const d = Math.hypot((i % SIZE) - spot.col, Math.floor(i / SIZE) - spot.row, height[i] + 1 - spot.z);
    return signalAt(20 * Math.log10(Math.max(d, 1)) + 20 * Math.log10(FREQUENCY) - 147.55, LIMIT);
  }));
  pages.set("shadow", picture((i) => (dark[i] ? SHADOW : null)));
  addEventListener("scroll", follow, { passive: true });
  follow();
  const place: [number, number, number] = [spot.row, spot.col, spot.z];
  const prior = await predict("prior_58", height, place);
  pages.set("prior", picture((i) => signalAt(prior.pl[i], LIMIT)));
  turnTo();
  const [ray, truth] = await Promise.all([predict("raynet_58", height, place), loadTruth(info, spot, "58")]);
  pages.set("fix", picture((i) => errorColour((ray.pl[i] - prior.pl[i]) / ERROR_DB)));
  pages.set("raynet", picture((i) => signalAt(ray.pl[i], LIMIT)));
  pages.set("error", picture((i) => (truth.valid[i] ? errorColour((ray.pl[i] - truth.pl[i]) / ERROR_DB) : [38, 40, 46])));
  const mine = score(ray.pl, truth, LIMIT).rmse, formula = score(prior.pl, truth, LIMIT).rmse;
  $("errorText").textContent = `Ray tracing is the reference. On this map the average error is ${mine.toFixed(1)} dB, and the formula alone has ${formula.toFixed(1)} dB. Grey is right, blue is too strong, red is too weak. Dark areas have no reference.`;
  turnTo();
}

start().catch((error) => { console.error(error); $("status").textContent = "The model could not run. Reload the page to try again."; });
results().catch(console.error);
