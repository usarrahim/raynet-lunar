// Small helpers that every page uses.
import { errorColour, signalColour } from "./colour";
import { sunlight } from "./ground";
import { SIZE, decodeHeight, decodeTruth, type Band, type Spot, type TerrainInfo, type Truth } from "./terrain";

export const TX_DBM = 20;
export const MIN_LOSS = 60; // loss of the strongest colour
export const ERROR_DB = 15; // end of the error colours
export const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
export const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

/** Call `step` with 0..1, slow at both ends. */
export function smooth(ms: number, step: (t: number) => void): Promise<void> {
  if (calm) { step(1); return Promise.resolve(); }
  return new Promise((done) => {
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(Math.max((now - start) / ms, 0), 1);
      step(t < 0.5 ? 4 * t * t * t : 1 - (2 - 2 * t) ** 3 / 2);
      if (t < 1) requestAnimationFrame(tick); else done();
    };
    requestAnimationFrame(tick);
  });
}

/** Draw a colour scale in a 256 x 1 canvas. */
export function drawBar(canvas: HTMLCanvasElement, kind: "signal" | "error"): void {
  const ctx = canvas.getContext("2d")!;
  for (let i = 0; i < 256; i++) {
    ctx.fillStyle = `rgb(${(kind === "error" ? errorColour(i / 127.5 - 1) : signalColour(i / 255)).join(" ")})`;
    ctx.fillRect(i, 0, 1, 1);
  }
}

/** Spread labels under a colour scale. */
export function ticks(element: HTMLElement, labels: string[]): void {
  element.replaceChildren(...labels.map((t) => Object.assign(document.createElement("span"), { textContent: t })));
}

/** RGBA picture, one colour per pixel. null = bare ground. */
export function picture(colour: (i: number) => [number, number, number] | null): Uint8Array {
  const out = new Uint8Array(SIZE * SIZE * 4);
  for (let i = 0; i < SIZE * SIZE; i++) {
    const c = colour(i);
    if (c) { out[4 * i] = c[0]; out[4 * i + 1] = c[1]; out[4 * i + 2] = c[2]; out[4 * i + 3] = 255; }
  }
  return out;
}

export const signalAt = (loss: number, limit: number): [number, number, number] | null =>
  loss <= limit ? signalColour((limit - loss) / (limit - MIN_LOSS)) : null;

async function steps(path: string): Promise<Uint16Array> {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`${path}: ${answer.status}`);
  return new Uint16Array(await answer.arrayBuffer());
}

export interface Loaded { info: TerrainInfo; height: Float32Array; light: Float32Array }
export const terrainList = async (): Promise<TerrainInfo[]> => (await fetch("terrains/index.json")).json();
export async function loadTerrain(info: TerrainInfo): Promise<Loaded> {
  const height = decodeHeight(await steps(`terrains/${info.id}/height.u16`), info.min, info.max);
  return { info, height, light: sunlight(height, SIZE) };
}
export const loadTruth = async (info: TerrainInfo, spot: Spot, band: Band): Promise<Truth> =>
  decodeTruth(await steps(`terrains/${info.id}/${spot.id}_${band}.u16`));
