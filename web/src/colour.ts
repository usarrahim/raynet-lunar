// Colour maps. Coverage: viridis (safe for colour-blind readers). Error: blue - grey - red.
type Rgb = [number, number, number];
const VIRIDIS: Rgb[] = [
  [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142],
  [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37],
];
const DIVERGING: Rgb[] = [[33, 82, 168], [120, 164, 222], [225, 226, 228], [230, 140, 118], [178, 34, 40]];

function pick(stops: Rgb[], t: number): Rgb {
  const x = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2), f = x - i;
  return [0, 1, 2].map((k) => stops[i][k] * (1 - f) + stops[i + 1][k] * f) as Rgb;
}

/** 0 = weakest usable signal, 1 = strongest. */
export const signalColour = (t: number): Rgb => pick(VIRIDIS, t);
/** -1 = predicted loss too low, +1 = too high. */
export const errorColour = (t: number): Rgb => pick(DIVERGING, (t + 1) / 2);
