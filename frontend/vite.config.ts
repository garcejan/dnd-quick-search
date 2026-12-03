import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The built files go into the Python package, which serves them from the same origin as the API.
// In dev, Vite proxies the API to `uv run dnd serve` on port 8000. changeOrigin stays false so the
// Host header matches the Origin header (the API refuses cross-site POSTs).
const api = { target: "http://127.0.0.1:8000", changeOrigin: false };

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    outDir: "../src/dnd_search/web/dist",
    emptyOutDir: true,
    assetsInlineLimit: 0, // no data: URLs, so the CSP needs no exceptions
    chunkSizeWarningLimit: 1000,
  },
  server: {
    port: 5173,
    proxy: {
      "/session": api,
      "/login": api,
      "/logout": api,
      "/ask": api,
      "/search": api,
      "/feedback": api,
      "/healthz": api,
      "/readyz": api,
    },
  },
});
