import { expect, test } from "vitest";
import { detail, mosaicPixel, sampleGrid } from "../src/ground";

const S = 256, N = 24;
const maps = Array.from({ length: N }, (_, m) => detail(S, 0, 0, 1000 + m * 7919));

/** Median over maps of the RMS second difference: a roughness that ignores a constant slope. */
function roughness(lag: number): number {
  const all = maps.map((h) => {
    let sum = 0, n = 0;
    for (let r = 0; r < S; r++) {
      for (let c = lag; c < S - lag; c++) { sum += (h[r * S + c + lag] - 2 * h[r * S + c] + h[r * S + c - lag]) ** 2; n++; }
    }
    return Math.sqrt(sum / n);
  }).sort((a, b) => a - b);
  return all[N / 2];
}

// medians of 400 random training terrains
test.each([[1, 0.022], [2, 0.046], [4, 0.142], [8, 0.368], [16, 0.901], [32, 1.993], [64, 3.582]])(
  "simulated ground is as rough as the training terrains at %i m", (lag, target) => {
    const ratio = roughness(lag) / target;
    console.log(lag, ratio.toFixed(2));
    expect(ratio).toBeGreaterThan(0.7);
    expect(ratio).toBeLessThan(1.35);
  });

test("the same place gives the same ground, and neighbours fit together", () => {
  const a = detail(64, 0, 0, 5), b = detail(64, 32, 0, 5);
  expect(detail(64, 0, 0, 5)).toEqual(a);
  for (let r = 0; r < 64; r++) expect(a[r * 64 + 40]).toBeCloseTo(b[r * 64 + 8], 3);
});

test("the interpolation keeps the samples and straight slopes", () => {
  const grid = Float32Array.from({ length: 64 }, (_, i) => 3 * (i >> 3) + 2 * (i & 7));
  expect(sampleGrid(grid, 8, 8, 3, 4)).toBeCloseTo(17, 5);
  expect(sampleGrid(grid, 8, 8, 3.25, 4.5)).toBeCloseTo(18.75, 5);
});

test("latitude 0, longitude 0 is the middle of the mosaic", () => {
  const p = mosaicPixel(0, 0);
  expect(p.row).toBeCloseTo(23039.5, 1);
  expect(p.col).toBeCloseTo(46079.5, 1);
});
