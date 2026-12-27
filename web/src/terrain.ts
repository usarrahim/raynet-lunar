// Terrain files and simple map maths. (row, col) = (y, x); pixel centres are integers.
export const SIZE = 256;
export type Band = "58" | "415";
export interface Spot { id: string; row: number; col: number; z: number; agl: number; rmse: Record<Band, number> }
export interface TerrainInfo { id: string; min: number; max: number; spots: Spot[] }
export interface Truth { pl: Float32Array; valid: Uint8Array }

/** uint16 steps -> metres. */
export function decodeHeight(steps: Uint16Array, min: number, max: number): Float32Array {
  return Float32Array.from(steps, (v) => min + (v / 65535) * (max - min));
}

/** uint16 (dB * 100, 0 = no ray-tracing result) -> pathloss and valid mask. */
export function decodeTruth(raw: Uint16Array): Truth {
  return { pl: Float32Array.from(raw, (v) => v / 100), valid: Uint8Array.from(raw, (v) => (v > 0 ? 1 : 0)) };
}

/** Bilinear terrain height. */
export function groundAt(height: Float32Array, row: number, col: number): number {
  const r0 = Math.min(Math.max(Math.floor(row), 0), SIZE - 2);
  const c0 = Math.min(Math.max(Math.floor(col), 0), SIZE - 2);
  const a = row - r0, b = col - c0, i = r0 * SIZE + c0;
  return (height[i] * (1 - b) + height[i + 1] * b) * (1 - a) + (height[i + SIZE] * (1 - b) + height[i + SIZE + 1] * b) * a;
}

/** Share of the map (0..1) with a pathloss of at most `limit` dB. */
export function coveredShare(pl: Float32Array, limit: number): number {
  let n = 0;
  for (const v of pl) if (v <= limit) n++;
  return n / pl.length;
}

/** RMSE on pixels with a ray-tracing result, and how often covered / not covered is right. */
export function score(pl: Float32Array, truth: Truth, limit: number): { rmse: number; agree: number } {
  let sum = 0, same = 0, n = 0;
  for (let i = 0; i < pl.length; i++) {
    if (!truth.valid[i]) continue;
    sum += (pl[i] - truth.pl[i]) ** 2;
    if (pl[i] <= limit === truth.pl[i] <= limit) same++;
    n++;
  }
  return { rmse: Math.sqrt(sum / n), agree: same / n };
}

/** Light from the north-west, 0..1. */
export function hillshade(height: Float32Array): Float32Array {
  const out = new Float32Array(SIZE * SIZE);
  const at = (r: number, c: number) =>
    height[Math.min(Math.max(r, 0), SIZE - 1) * SIZE + Math.min(Math.max(c, 0), SIZE - 1)];
  const [lx, ly, lz] = [-0.5, -0.5, 0.7071];
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const gx = (at(r, c + 1) - at(r, c - 1)) * 1.1;
      const gy = (at(r + 1, c) - at(r - 1, c)) * 1.1;
      const shade = (-gx * lx - gy * ly + lz) / Math.sqrt(gx * gx + gy * gy + 1);
      out[r * SIZE + c] = Math.min(Math.max(shade, 0), 1);
    }
  }
  return out;
}
