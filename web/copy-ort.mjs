// Copy the one WASM build we use next to the site, so no CDN is needed.
import { copyFileSync, mkdirSync, readdirSync, rmSync } from "node:fs";
mkdirSync("public/ort", { recursive: true });
for (const name of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) {
  copyFileSync(`node_modules/onnxruntime-web/dist/${name}`, `public/ort/${name}`);
}

// "--clean" runs after the build: Vite adds a second copy of the same 15 MB file that is never read.
if (process.argv.includes("--clean")) {
  for (const name of readdirSync("dist/assets")) {
    if (name.startsWith("ort-wasm") && name.endsWith(".wasm")) rmSync(`dist/assets/${name}`);
  }
}
