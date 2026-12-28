// Builds the 1 km scene around a place off the main thread.
import { SCENE, STEP, detail, fetchCoarse, sampleGrid, stereo, type Ask, type Ground, type Site } from "./ground";

async function measured(base: string, site: Site, lat: number, lon: number): Promise<Float32Array> {
  const answer = await fetch(`${base}moon/${site.id}.f32`);
  if (!answer.ok) throw new Error(`${site.id}: ${answer.status}`);
  const grid = new Float32Array(await answer.arrayBuffer());
  const p = stereo(lat, lon), n = site.cells;
  const out = new Float32Array(SCENE * SCENE);
  const row0 = (site.y0 - p.y) / site.step, col0 = (p.x - site.x0) / site.step;
  for (let r = 0; r < SCENE; r++) {
    for (let c = 0; c < SCENE; c++) {
      out[r * SCENE + c] = sampleGrid(grid, n, n, row0 + (r - SCENE / 2) / site.step, col0 + (c - SCENE / 2) / site.step);
    }
  }
  return out;
}

async function simulated(lat: number, lon: number): Promise<Float32Array> {
  const coarse = await fetchCoarse(lat, lon, SCENE / 2);
  const seed = (Math.round(lat * 2000) * 73856093) ^ (Math.round(lon * 2000) * 19349663);
  const out = detail(SCENE, -SCENE / 2, -SCENE / 2, seed | 0);
  for (let r = 0; r < SCENE; r++) {
    for (let c = 0; c < SCENE; c++) {
      out[r * SCENE + c] += sampleGrid(coarse.data, coarse.rows, coarse.cols,
        coarse.row - coarse.row0 + (r - SCENE / 2) / STEP, coarse.col - coarse.col0 + (c - SCENE / 2) / coarse.perCol);
    }
  }
  return out;
}

/** Sunlight from the west, 24 degrees high, with cast shadows. 0..1 */
function sunlight(h: Float32Array): Float32Array {
  const out = new Float32Array(SCENE * SCENE);
  const el = (24 * Math.PI) / 180, fall = Math.tan(el);
  const lx = -Math.cos(el) * 0.94, ly = -Math.cos(el) * 0.34, lz = Math.sin(el);
  for (let r = 0; r < SCENE; r++) {
    let edge = -Infinity; // height of the shadow line
    for (let c = 0; c < SCENE; c++) {
      const i = r * SCENE + c;
      const gx = (h[r * SCENE + Math.min(c + 1, SCENE - 1)] - h[r * SCENE + Math.max(c - 1, 0)]) / 2;
      const gy = (h[Math.min(r + 1, SCENE - 1) * SCENE + c] - h[Math.max(r - 1, 0) * SCENE + c]) / 2;
      const direct = Math.max((-gx * lx - gy * ly + lz) / Math.hypot(gx, gy, 1), 0);
      edge = Math.max(edge - fall, h[i]);
      const open = 1 - Math.min(Math.max((edge - h[i]) / 0.8, 0), 1);
      out[i] = Math.min(0.08 + 1.12 * direct * open, 1);
    }
  }
  return out;
}

onmessage = async (event: MessageEvent<Ask>) => {
  const { base, lat, lon, site } = event.data;
  try {
    const height = site ? await measured(base, site, lat, lon) : await simulated(lat, lon);
    const level = height[(SCENE / 2) * SCENE + SCENE / 2];
    const light = sunlight(height);
    postMessage({ height, light, level } satisfies Ground, { transfer: [height.buffer, light.buffer] });
  } catch (error) {
    postMessage({ error: String(error) });
  }
};
