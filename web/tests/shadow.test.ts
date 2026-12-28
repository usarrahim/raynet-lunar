import { expect, test } from "vitest";
import { hidden } from "../src/shadow";

test("a wall hides the ground behind it, and only that", () => {
  const height = new Float32Array(256 * 256);
  for (let r = 0; r < 256; r++) height[r * 256 + 100] = 10; // a 10 m wall at column 100
  const dark = hidden(height, 128, 50, 3);
  expect(dark[128 * 256 + 80]).toBe(0);
  expect(dark[128 * 256 + 100]).toBe(0); // the top of the wall
  expect(dark[128 * 256 + 150]).toBe(1);
  expect(dark[128 * 256 + 20]).toBe(0); // other side
});
