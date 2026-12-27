import { defineConfig } from "vite";

// base "./" lets the same build run locally and in the /raynet-lunar/ folder of GitHub Pages.
export default defineConfig({ base: "./", worker: { format: "es" }, build: { target: "es2022" } });
