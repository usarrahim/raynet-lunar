// Terrain at 1 m steps for any place on the Moon.
//
// Large shape: real LOLA heights, one value every 118 m, read live from the USGS mosaic.
// Small shape: simulated. The noise is fitted to the roughness of the training terrains, so the
// network sees the kind of ground it knows. See tests/ground.test.ts for the target numbers.

export const MOON_R = 1737400;
export const STEP = 118.4505876; // metres per pixel of the mosaic
export const COLS = 92160, ROWS = 46080;
const FIRST = 738233, ROW_BYTES = COLS * 2; // uncompressed int16, one strip per row
const MOSAIC = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Lunar_LRO_LOLA_Global_LDEM_118m_Mar2014.tif";

export const SCENE = 1024; // pixels and metres
export interface Site { id: string; name: string; lat: number; lon: number; cells: number; x0: number; y0: number; step: number }
export interface Ask { base: string; lat: number; lon: number; site: Site | null }
export interface Ground { height: Float32Array; light: Float32Array; level: number }

/** South polar stereographic position in metres. */
export function stereo(lat: number, lon: number): { x: number; y: number } {
  const rho = 2 * MOON_R * Math.tan(((90 + lat) * Math.PI) / 360), l = (lon * Math.PI) / 180;
  return { x: rho * Math.sin(l), y: rho * Math.cos(l) };
}

/** Real heights around a place. Rows go south, columns go east. */
export interface Coarse { rows: number; cols: number; data: Float32Array; row0: number; col0: number; row: number; col: number; perCol: number }

/** Mosaic pixel position (pixel centres are integers). */
export function mosaicPixel(lat: number, lon: number): { row: number; col: number } {
  const rad = Math.PI / 180;
  return { row: (2729101.538304 - lat * rad * MOON_R) / STEP - 0.5, col: (lon * rad * MOON_R + 5458203.076608) / STEP - 0.5 };
}

/** Ask for some bytes of the mosaic. A request that hangs is sent again. */
async function readBytes(from: number, length: number): Promise<ArrayBuffer> {
  for (let attempt = 1; ; attempt++) {
    try {
      const answer = await fetch(MOSAIC, { headers: { Range: `bytes=${from}-${from + length - 1}` }, signal: AbortSignal.timeout(3000 + 2000 * attempt) });
      if (answer.status !== 206) throw new Error(`height mosaic: ${answer.status}`);
      return await answer.arrayBuffer();
    } catch (error) {
      if (attempt === 4) throw error;
    }
  }
}

/** Read the heights that cover `half` metres around a place. Each mosaic row is one small request. */
export async function fetchCoarse(lat: number, lon: number, half: number): Promise<Coarse> {
  const { row, col } = mosaicPixel(lat, lon);
  const perCol = STEP * Math.max(Math.cos((lat * Math.PI) / 180), 0.01);
  const down = Math.ceil(half / STEP) + 2, side = Math.min(Math.ceil(half / perCol) + 2, 2000);
  const rows = 2 * down + 1, cols = 2 * side + 1;
  const row0 = Math.round(row) - down, col0 = Math.round(col) - side;
  const data = new Float32Array(rows * cols);
  await Promise.all(Array.from({ length: rows }, async (_, i) => {
    const r = Math.min(Math.max(row0 + i, 0), ROWS - 1);
    // the row may cross the 180 degree line, so it can need two pieces
    for (let done = 0; done < cols;) {
      const c = (((col0 + done) % COLS) + COLS) % COLS;
      const n = Math.min(cols - done, COLS - c);
      const from = FIRST + r * ROW_BYTES + 2 * c;
      const view = new DataView(await readBytes(from, 2 * n));
      for (let k = 0; k < n; k++) data[i * cols + done + k] = view.getInt16(2 * k, true) * 0.5;
      done += n;
    }
  }));
  return { rows, cols, data, row0, col0, row, col, perCol };
}

/** Smooth curve through 4 samples (Catmull-Rom). */
function cubic(a: number, b: number, c: number, d: number, t: number): number {
  return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
}

/** Smooth interpolation in a regular grid. */
export function sampleGrid(data: Float32Array, rows: number, cols: number, row: number, col: number): number {
  const r = Math.floor(row), c = Math.floor(col);
  const line = (k: number): number => {
    const i = Math.min(Math.max(r + k, 0), rows - 1) * cols;
    const at = (m: number) => data[i + Math.min(Math.max(c + m, 0), cols - 1)];
    return cubic(at(-1), at(0), at(1), at(2), col - c);
  };
  return cubic(line(-1), line(0), line(1), line(2), row - r);
}

// ---------- simulated small detail ----------

function hash(x: number, y: number, seed: number): number {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(seed, 1274126177);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = Math.imul(h ^ (h >>> 16), 2246822519);
  return ((h ^ (h >>> 15)) >>> 0) / 4294967296;
}

/** Gradient noise with unit spacing, about -0.7..0.7. */
export function noise(x: number, y: number, seed: number): number {
  const xi = Math.floor(x), yi = Math.floor(y), a = x - xi, b = y - yi;
  const g = (i: number, j: number): number => {
    const t = hash(xi + i, yi + j, seed) * 2 * Math.PI;
    return Math.cos(t) * (a - i) + Math.sin(t) * (b - j);
  };
  const u = a * a * a * (a * (a * 6 - 15) + 10), v = b * b * b * (b * (b * 6 - 15) + 10);
  return (g(0, 0) * (1 - u) + g(1, 0) * u) * (1 - v) + (g(0, 1) * (1 - u) + g(1, 1) * u) * v;
}

/** [spacing in metres, amplitude in metres] */
export const OCTAVES: [number, number][] = [[150, 8.2], [75, 3.9], [38, 1.75], [19, 0.68], [9.5, 0.2], [4.8, 0.02], [2.3, 0.025]];

/** Add craters to a map whose pixel (0, 0) is at (x0, y0) metres. A cell owns at most one crater. */
function addCraters(out: Float32Array, size: number, x0: number, y0: number, seed: number, cell: number, rMin: number, rMax: number, chance: number): void {
  const reach = rMax * 2.2;
  for (let cy = Math.floor((y0 - reach) / cell); cy * cell < y0 + size + reach; cy++) {
    for (let cx = Math.floor((x0 - reach) / cell); cx * cell < x0 + size + reach; cx++) {
      if (hash(cx, cy, seed) > chance) continue;
      const px = (cx + hash(cx, cy, seed + 1)) * cell - x0, py = (cy + hash(cx, cy, seed + 2)) * cell - y0;
      const t = hash(cx, cy, seed + 3);
      const r = rMin / Math.sqrt(1 - t * (1 - (rMin / rMax) ** 2)); // many small ones, few large ones
      const depth = r * (0.08 + 0.2 * hash(cx, cy, seed + 4)); // old craters are shallow
      for (let y = Math.max(0, Math.ceil(py - 2.2 * r)); y <= Math.min(size - 1, py + 2.2 * r); y++) {
        for (let x = Math.max(0, Math.ceil(px - 2.2 * r)); x <= Math.min(size - 1, px + 2.2 * r); x++) {
          const d = Math.hypot(x - px, y - py) / r;
          const bowl = d < 1.1 ? (1 - (d / 1.1) ** 2) ** 2 : 0; // smooth, like an old crater
          out[y * size + x] += depth * (0.2 * Math.exp(-(((d - 1.05) / 0.3) ** 2)) - bowl);
        }
      }
    }
  }
}

/** Simulated detail in metres, (size x size) at 1 m. The same place always gives the same ground. */
export function detail(size: number, x0: number, y0: number, seed: number): Float32Array {
  const out = new Float32Array(size * size);
  OCTAVES.forEach(([spacing, amplitude], k) => {
    const c = Math.cos(k * 1.1), s = Math.sin(k * 1.1); // turn each layer, so no grid is visible
    for (let r = 0; r < size; r++) {
      for (let q = 0; q < size; q++) {
        const x = (x0 + q) / spacing, y = (y0 + r) / spacing;
        out[r * size + q] += amplitude * noise(c * x - s * y, s * x + c * y, seed + k * 101);
      }
    }
  });
  addCraters(out, size, x0, y0, seed + 900, 60, 2.5, 9, 0.35);
  addCraters(out, size, x0, y0, seed + 950, 170, 10, 34, 0.4);
  return out;
}

/** Sunlight from the west, 24 degrees high, with cast shadows. 0..1 */
export function sunlight(h: Float32Array, size: number): Float32Array {
  const out = new Float32Array(size * size);
  const el = (24 * Math.PI) / 180, fall = Math.tan(el);
  const lx = -Math.cos(el) * 0.94, ly = -Math.cos(el) * 0.34, lz = Math.sin(el);
  for (let r = 0; r < size; r++) {
    let edge = -Infinity; // height of the shadow line
    for (let c = 0; c < size; c++) {
      const i = r * size + c;
      const gx = (h[r * size + Math.min(c + 1, size - 1)] - h[r * size + Math.max(c - 1, 0)]) / 2;
      const gy = (h[Math.min(r + 1, size - 1) * size + c] - h[Math.max(r - 1, 0) * size + c]) / 2;
      const direct = Math.max((-gx * lx - gy * ly + lz) / Math.hypot(gx, gy, 1), 0);
      edge = Math.max(edge - fall, h[i]);
      const open = 1 - Math.min(Math.max((edge - h[i]) / 0.8, 0), 1);
      out[i] = Math.min(0.08 + 1.12 * direct * open, 1);
    }
  }
  return out;
}
