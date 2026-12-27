import { expect, test } from "vitest";
import { errorColour, signalColour } from "../src/colour";
import { SIZE, coveredShare, decodeHeight, decodeTruth, groundAt, hillshade, score } from "../src/terrain";

test("height steps go back to metres", () => {
  expect([...decodeHeight(Uint16Array.of(0, 65535), -5, 10)]).toEqual([-5, 10]);
});

test("ground height is bilinear and stays inside the map", () => {
  const plane = Float32Array.from({ length: SIZE * SIZE }, (_, i) => 2 * Math.floor(i / SIZE) + (i % SIZE));
  expect(groundAt(plane, 10.5, 20.25)).toBeCloseTo(41.25, 3);
  expect(groundAt(plane, 255, 255)).toBeCloseTo(765, 3);
});

test("score uses only pixels with a ray-tracing result", () => {
  const truth = decodeTruth(Uint16Array.of(10000, 0, 13000, 11900));
  const s = score(Float32Array.of(103, 999, 130, 121), truth, 120);
  expect(s.rmse).toBeCloseTo(Math.sqrt((9 + 0 + 4) / 3), 4);
  expect(s.agree).toBeCloseTo(2 / 3, 6);
});

test("covered share counts the limit itself", () => {
  expect(coveredShare(Float32Array.of(100, 120, 121, 140), 120)).toBe(0.5);
});

test("flat ground has one shade, and colours stay in range", () => {
  expect(new Set(hillshade(new Float32Array(SIZE * SIZE))).size).toBe(1);
  expect(signalColour(1)).toEqual([253, 231, 37]);
  expect(signalColour(-3)).toEqual([68, 1, 84]);
  expect(errorColour(0)).toEqual([225, 226, 228]);
});
