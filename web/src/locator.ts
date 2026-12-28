// A small real photo around the place, with the size of the 3D scene drawn on it.
import { SCENE, MOON_R } from "./ground";
import { TILES } from "./globe";

const LEVEL = 7, TILE = 256;

/** Draw about 60 km of the NASA mosaic. Returns the width in km, or 0 near the poles where the map is stretched. */
export async function locate(canvas: HTMLCanvasElement, lat: number, lon: number): Promise<number> {
  if (Math.abs(lat) > 80) return 0;
  const perPixel = 180 / 2 ** LEVEL / TILE, metres = (perPixel * Math.PI * MOON_R) / 180;
  const squeeze = Math.cos((lat * Math.PI) / 180); // the map is stretched from west to east
  const km = 60, w = canvas.width, h = canvas.height, zoom = (w * metres) / (km * 1000); // canvas px per map px
  const x = (lon + 180) / perPixel, y = (90 - lat) / perPixel;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#2a2d33";
  ctx.fillRect(0, 0, w, h);
  const halfX = w / 2 / zoom / squeeze, halfY = h / 2 / zoom, cols = 2 ** (LEVEL + 1);
  const jobs: Promise<void>[] = [];
  for (let r = Math.floor((y - halfY) / TILE); r <= (y + halfY) / TILE; r++) {
    for (let c = Math.floor((x - halfX) / TILE); c <= (x + halfX) / TILE; c++) {
      jobs.push((async () => {
        const answer = await fetch(`${TILES}/${LEVEL}/${r}/${((c % cols) + cols) % cols}.jpg`);
        if (!answer.ok) throw new Error(String(answer.status));
        const image = await createImageBitmap(await answer.blob());
        ctx.drawImage(image, w / 2 + (c * TILE - x) * zoom * squeeze, h / 2 + (r * TILE - y) * zoom, TILE * zoom * squeeze + 1, TILE * zoom + 1);
      })());
    }
  }
  await Promise.all(jobs);
  const box = Math.max((SCENE / (km * 1000)) * w, 5);
  ctx.strokeStyle = "#000a"; ctx.lineWidth = 5; ctx.strokeRect((w - box) / 2, (h - box) / 2, box, box);
  ctx.strokeStyle = "#f2dd4c"; ctx.lineWidth = 2.5; ctx.strokeRect((w - box) / 2, (h - box) / 2, box, box);
  return km;
}
