# Lightweight frontend (`frontend-lite/`)

The upstream `frontend/` is a Next.js 16 app. That brings a large runtime and
build tree even though the studio is a single client-rendered page:

- installed Next standalone app: ~54 MB (`node_modules` + `.next` server)
- bundled Node 22 directory: ~205 MB (of which npm/corepack/headers are ~86 MB)
- source `node_modules`: ~710 MB
- page JS + CSS: ~759 KB raw / ~223 KB gzip across 10 files

`frontend-lite/` keeps the same React components, Tailwind v4 theme and UI
behaviour, but builds it with Vite and serves it from one small Hono server
bundled into a single `.mjs` file.

## What changed

| Piece | Upstream (`frontend/`) | Lite (`frontend-lite/`) |
| :--- | :--- | :--- |
| UI runtime | Next.js 16 App Router + React 19 | Vite 7 + React 19 SPA |
| Server | Next standalone server + `app/api/*` routes | Hono in one 38 KB `index.mjs` (static files, `/api` proxy, backend daemon supervisor) |
| Styling | Tailwind v4 via PostCSS | Tailwind v4 via `@tailwindcss/vite` (same `globals.css`) |
| Fonts | `next/font/google` (build-time download) | 3 Latin woff2 subsets self-hosted under `/fonts` (~56 KB) |
| Theme switching | `next-themes` | a ~50-line React context + `localStorage` key `bonsai-theme` |
| Navigation | `next/link` | plain `<a href="/">` |
| Icons | `lucide-react` (~50 MB installed) | 10 inline SVG icons in `components/icons.tsx` (Lucide-derived), dependency removed |
| Moderation | `bad-words` in client and Next route | `bad-words` only in the Hono server; client only blocks empty prompts |
| Runtime dependencies | `next`, `react`, `react-dom`, radix, lucide, etc. in 51 MB `node_modules` | none: client is static files, server is one bundled file |
| Build output | `.next/standalone` ~54 MB | `dist/` ~408 KB + `dist-server/index.mjs` ~38 KB |
| Page JS + CSS | 759 KB raw / 223 KB gzip, 10 files | ~294 KB raw / ~88.4 KB gzip, 2 files |
| Source `node_modules` | 710 MB | 125 MB (build-only, not installed) |

Why the old tree was 710 MB: `next` and its SWC compiler binaries,
`eslint-config-next`/ESLint, TypeScript, PostCSS/Tailwind, vitest and
`lucide-react`'s full icon source tree. React and ReactDOM themselves are only
a few MB (`react-dom` is ~7 MB installed). The lite tree keeps only Vite,
esbuild, Tailwind, TypeScript and the React build tooling, and none of it ships
at runtime. After cleanup, `frontend-lite/package.json` has 7 runtime
dependencies (`react`, `react-dom`, `hono`, `bad-words`, `clsx`,
`tailwind-merge`, `class-variance-authority`); unused Radix packages, the
unused `card`/`collapsible` components, unused brand SVGs and non-Latin font
subsets were removed.

The client bundle is still real React 19, not Preact or vanilla JS: the
existing components work unchanged, and ~81 KB gzipped is small enough that
swapping React for Preact would save only ~35 KB more at the cost of
compatibility risk with radix/lucide. If that last ~35 KB matters, aliasing
`react`/`react-dom` to `preact/compat` in `vite.config.ts` is the next step.

## Options considered

1. **Vite + React + Hono (chosen).** Same UI components, tiny static build,
   one bundled server file, keeps the `/api/*` contract and server-side prompt
   moderation, works with any backend URL (CPU, MLX or gemlite).
2. **Static SPA served directly by `backend_cpu/` FastAPI (no Node at all).**
   Smallest local install (under 1 MB + the Python backend that already runs),
   but couples UI serving to the CPU backend and loses the standalone Hono
   server for GPU/MLX setups. Reasonable later if the Node binary's 119 MB is
   the remaining concern on this laptop.
3. **Next.js static export.** Removes the Next server, but keeps the Next/React
   build tree and still needs a proxy/moderation server; not much smaller than
   option 1.
4. **Preact + htm / vanilla JS rewrite.** Smallest client (tens of KB), but
   requires rewriting all components and risks visual regressions; unnecessary
   once the 92 KB gzip React build was achieved.
5. **Keep Next, strip dependencies.** Would not shrink the Next runtime /
   standalone `node_modules` meaningfully.

## Build and run

```sh
cd frontend-lite
npm ci
npm run build          # vite build + scripts/build-server.mjs (esbuild)
PORT=3000 BACKEND_URL=http://127.0.0.1:8000 npm start
```

Dev mode:

```sh
BACKEND_URL=http://127.0.0.1:8000 npm run dev   # Vite on http://127.0.0.1:5173, proxies /api to backend
```

Environment variables for the bundled server:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `BACKEND_URL` | `http://127.0.0.1:8000` | Backend origin for `/api/backends`, `/api/generate`, `/api/generate/compare`. `NEXT_PUBLIC_BACKEND_URL` is accepted as a fallback. |
| `PORT` | `3000` | UI port. |
| `HOSTNAME` / `HOST` | `127.0.0.1` | Bind address. |
| `UI_DIST` | `<server dir>/../dist` | Static build directory. |

Routes: `GET /api/backends` (proxies `/backends`), `POST /api/generate`
(server-side prompt moderation then proxies `/generate`), `POST
/api/generate/compare`, `GET /api/model`, `POST /api/model/download`, `POST
/api/model/cancel`, `GET /health`, and static files with SPA fallback and
gzip. The proxy uses `node:http`/`node:https` with no client timeout, so
multi-minute CPU renders are not cut off at undici's 5-minute headers timeout.

### Supervised backend daemon

With `BACKEND_MANAGE=1`, the Hono server spawns
`$BACKEND_PYTHON -m backend_cpu serve` as a child process, waits for its
`/healthz` before proxying API calls, and terminates it on `SIGTERM`/`SIGINT`
or exit. The `image-studio` service therefore starts and stops the backend
with the app; no separate backend service is needed. The UI shows a
"Download the Bonsai model" panel with progress and a download button while
the checkpoint is missing.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `BACKEND_MANAGE` | off | Set `1` to supervise the local CPU backend as a child process. |
| `BACKEND_PYTHON` | unset | Python interpreter for the managed backend (for example `/opt/image-studio/venv/bin/python`). |
| `BACKEND_WORKDIR` | unset | Directory containing `backend_cpu/`; also added to `PYTHONPATH`. |

## Installed Linux layout

- `/opt/image-studio/dist` (or `~/.local/share/image-studio/dist`) — Vite build
- `/opt/image-studio/server/index.mjs` — bundled Hono server
- `/opt/image-studio/node/bin/node` — Node binary only (119 MB; npm removed)
- `/opt/image-studio/venv` — Python 3.12 / CPU-torch environment for `backend_cpu` (about 880 MB unpacked)
- systemd unit runs `node /opt/image-studio/server/index.mjs`, which spawns
  and stops the backend daemon; settings come from `/etc/default/image-studio`

With the bundled Node binary the UI is about 120 MB (down from 259 MB); if a
host Node is used instead, the installed UI is under 0.5 MB. The `.deb` with
the bundled backend runtime is about 188 MB (installed about 1.0 GB); the
model weights are not included and are downloaded in the UI on demand.
The legacy `frontend/node_modules` and `frontend/.next` build artifacts were
moved to the trash; only the upstream source remains.
