// Builds the 1 km scene around a place off the main thread.
import { SCENE, STEP, detail, fetchCoarse, sampleGrid, stereo, sunlight, type Ask, type Ground, type Site } from "./ground";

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

onmessage = async (event: MessageEvent<Ask>) => {
  const { base, lat, lon, site } = event.data;
  try {
    const height = site ? await measured(base, site, lat, lon) : await simulated(lat, lon);
    const level = height[(SCENE / 2) * SCENE + SCENE / 2];
    const light = sunlight(height, SCENE);
    postMessage({ height, light, level } satisfies Ground, { transfer: [height.buffer, light.buffer] });
  } catch (error) {
    postMessage({ error: String(error) });
  }
};
