// Which ground is hidden behind a hill, by walking from the transmitter to every pixel.
import { SIZE, groundAt } from "./terrain";

/** 1 = no direct line from the transmitter (height z) to a receiver 1 m above the ground. */
export function hidden(height: Float32Array, row: number, col: number, z: number): Uint8Array {
  const out = new Uint8Array(SIZE * SIZE);
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const i = r * SIZE + c, d = Math.hypot(r - row, c - col), n = Math.floor(d);
      const slope = (height[i] + 1 - z) / Math.max(d, 1e-6);
      for (let k = 1; k < n; k++) {
        const t = k / d;
        if ((groundAt(height, row + (r - row) * t, col + (c - col) * t) - z) / k > slope) { out[i] = 1; break; }
      }
    }
  }
  return out;
}
