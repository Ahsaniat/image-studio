import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import path from "node:path";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const backend = (env.BACKEND_URL || env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
  return {
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        "@": path.resolve(__dirname, "src"),
      },
    },
    build: {
      target: "es2020",
      sourcemap: false,
    },
    server: {
      host: "127.0.0.1",
      port: 5173,
      proxy: {
        "/api/backends": {
          target: backend,
          rewrite: (p) => p.replace(/^\/api/, ""),
          changeOrigin: true,
        },
        "/api/generate": {
          target: backend,
          rewrite: (p) => p.replace(/^\/api/, ""),
          changeOrigin: true,
        },
      },
    },
  };
});
