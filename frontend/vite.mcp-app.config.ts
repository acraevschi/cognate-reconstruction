import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

/**
 * Dedicated Vite single-file build config compiling the Antigravity MCP App
 * side-pane bundle (`ui://cognate-workspace/tree.html`) directly into
 * `cognate_reconstruction/mcp_app_static/tree.html` (<= 10 MiB, zero CDN deps).
 */
export default defineConfig({
  root: path.resolve(__dirname, "src/mcp-app"),
  plugins: [react(), tailwindcss(), viteSingleFile()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  build: {
    outDir: path.resolve(__dirname, "../cognate_reconstruction/mcp_app_static"),
    emptyOutDir: true,
    sourcemap: false,
    target: "es2022",
    assetsInlineLimit: 100_000_000,
    cssCodeSplit: false,
    rollupOptions: {
      input: path.resolve(__dirname, "src/mcp-app/tree.html"),
    },
  },
});
