import { defineConfig } from "vite";

// base "./" lets the same build run locally and in the /raynet-lunar/ folder of GitHub Pages.
export default defineConfig({
  base: "./",
  worker: { format: "es" },
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 800, // three.js
    rollupOptions: { input: ["index.html", "check.html", "how.html"] },
  },
});
