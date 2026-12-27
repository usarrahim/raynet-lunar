// Best transmitter position: screen a grid with the fast physics model, check the top with RayNet.
import { predict } from "./model";
import { coveredShare, groundAt } from "./terrain";

export const GRID = Array.from({ length: 14 }, (_, i) => 11 + i * 18); // 14 x 14 = 196 positions
export const KEEP = 8;

/** Indices of the largest values. Equal values keep the lower index first. */
export function top(values: number[], count: number): number[] {
  return values.map((_, i) => i).sort((a, b) => values[b] - values[a] || a - b).slice(0, count);
}

export async function findBest(
  height: Float32Array, agl: number, limit: number, models: [string, string],
  progress: (done: number, total: number) => void, stopped: () => boolean,
): Promise<{ row: number; col: number; share: number } | null> {
  const sites = GRID.flatMap((row) => GRID.map((col) => ({ row, col })));
  const total = sites.length + KEEP;
  let done = 0;
  const shareOf = async (model: string, s: { row: number; col: number }): Promise<number> => {
    const { pl } = await predict(model, height, [s.row, s.col, groundAt(height, s.row, s.col) + agl]);
    progress(++done, total);
    return coveredShare(pl, limit);
  };
  const first: number[] = [];
  for (const site of sites) {
    if (stopped()) return null;
    first.push(await shareOf(models[0], site));
  }
  const kept = top(first, KEEP);
  const second: number[] = [];
  for (const i of kept) {
    if (stopped()) return null;
    second.push(await shareOf(models[1], sites[i]));
  }
  if (stopped()) return null;
  const best = top(second, 1)[0];
  return { ...sites[kept[best]], share: second[best] };
}
