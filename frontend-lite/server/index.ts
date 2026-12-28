// Lightweight replacement for the Next.js server + /api route handlers.
// Serves the Vite build from dist/ and proxies /api/* to the configured
// image backend using node:http (no fetch header timeout, so multi-minute CPU
// renders are not cut off at 5 minutes).

import http from "node:http";
import https from "node:https";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { spawn, type ChildProcess } from "node:child_process";
import { existsSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { Hono } from "hono";
import { Filter } from "bad-words";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(process.env.UI_DIST || path.join(__dirname, "..", "dist"));
const BACKEND_URL = (
  process.env.BACKEND_URL ||
  process.env.NEXT_PUBLIC_BACKEND_URL ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");
const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOSTNAME || process.env.HOST || "127.0.0.1";

const BACKEND_MANAGE = ["1", "true", "yes", "on"].includes(
  (process.env.BACKEND_MANAGE || "").toLowerCase(),
);
const BACKEND_PYTHON = process.env.BACKEND_PYTHON || "";
const BACKEND_WORKDIR = process.env.BACKEND_WORKDIR || "";
const backendUrlParts = new URL(BACKEND_URL);
const BACKEND_HOST =
  backendUrlParts.hostname === "localhost" ? "127.0.0.1" : backendUrlParts.hostname;
const BACKEND_PORT = Number(process.env.BACKEND_PORT || backendUrlParts.port || 8000);

const MODERATION_REJECT_MESSAGE =
  "This prompt can't be generated. Please try a different one.";

const filter = new Filter();

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
  ".woff": "font/woff",
  ".ttf": "font/ttf",
  ".txt": "text/plain; charset=utf-8",
  ".map": "application/json; charset=utf-8",
};

const COMPRESSIBLE = new Set([
  "text/html; charset=utf-8",
  "text/javascript; charset=utf-8",
  "text/css; charset=utf-8",
  "application/json; charset=utf-8",
  "image/svg+xml",
  "text/plain; charset=utf-8",
]);

interface StaticFile {
  body: Uint8Array;
  gz: Uint8Array | null;
  type: string;
  cacheControl: string;
}

const staticCache = new Map<string, StaticFile | null>();

function cacheControlFor(relPath: string): string {
  if (relPath === "index.html") return "no-store";
  if (relPath.startsWith("assets/") || relPath.startsWith("fonts/")) {
    return "public, max-age=31536000, immutable";
  }
  return "public, max-age=3600";
}

function loadStatic(relPath: string): StaticFile | null {
  if (staticCache.has(relPath)) return staticCache.get(relPath) ?? null;

  // Normalise and confine to DIST_DIR (no traversal outside the build output).
  const normalised = path.posix.normalize("/" + relPath).replace(/^\/+/, "");
  const abs = path.resolve(DIST_DIR, normalised);
  if (abs !== DIST_DIR && !abs.startsWith(DIST_DIR + path.sep)) {
    staticCache.set(relPath, null);
    return null;
  }
  if (!existsSync(abs) || !statSync(abs).isFile()) {
    staticCache.set(relPath, null);
    return null;
  }

  const type = MIME[path.extname(abs).toLowerCase()] ?? "application/octet-stream";
  const raw = readFileSync(abs);
  const compressible = COMPRESSIBLE.has(type) && raw.length >= 512;
  const file: StaticFile = {
    body: new Uint8Array(raw),
    gz: compressible ? new Uint8Array(gzipSync(raw, { level: 9 })) : null,
    type,
    cacheControl: cacheControlFor(normalised),
  };
  staticCache.set(relPath, file);
  return file;
}

interface ProxyResult {
  status: number;
  headers: http.IncomingHttpHeaders;
  body: Buffer;
}

function proxyRequest(
  method: string,
  url: string,
  headers: Record<string, string>,
  body?: string | Buffer,
): Promise<ProxyResult> {
  return new Promise((resolve, reject) => {
    const target = new URL(url);
    const lib = target.protocol === "https:" ? https : http;
    const req = lib.request(
      target,
      { method, headers: { ...headers, host: target.host } },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => {
          resolve({
            status: res.statusCode ?? 502,
            headers: res.headers,
            body: Buffer.concat(chunks),
          });
        });
        res.on("error", reject);
      },
    );
    // No client-side timeout: CPU renders can take tens of minutes.
    req.setTimeout(0);
    req.on("error", reject);
    if (body !== undefined) req.write(body);
    req.end();
  });
}

// ── Managed backend daemon lifecycle ─────────────────────────────────────────
// When BACKEND_MANAGE=1 the Hono server owns the CPU backend as a child
// process: it starts with the UI, and is terminated when the UI exits.

let backendChild: ChildProcess | null = null;
let backendKnownReady = false;
let shuttingDown = false;

function spawnBackend(): void {
  if (!BACKEND_MANAGE || backendChild || shuttingDown) return;
  if (!BACKEND_PYTHON) {
    console.error("BACKEND_MANAGE=1 but BACKEND_PYTHON is not set; backend not started.");
    return;
  }
  const args = [
    "-m",
    "backend_cpu",
    "serve",
    "--host",
    BACKEND_HOST,
    "--port",
    String(BACKEND_PORT),
  ];
  const pythonPath = [BACKEND_WORKDIR, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter);
  console.log(`starting managed backend: ${BACKEND_PYTHON} ${args.join(" ")}`);
  const child = spawn(BACKEND_PYTHON, args, {
    cwd: BACKEND_WORKDIR || undefined,
    env: {
      ...process.env,
      PYTHONPATH: pythonPath,
      PYTHONUNBUFFERED: "1",
      PYTHONDONTWRITEBYTECODE: "1",
    },
    stdio: "inherit",
  });
  backendChild = child;
  child.on("exit", (code, signal) => {
    console.log(`managed backend exited code=${code} signal=${signal}`);
    backendKnownReady = false;
    if (backendChild === child) backendChild = null;
  });
  child.on("error", (error) => {
    console.error("managed backend failed to start", error);
    backendKnownReady = false;
    if (backendChild === child) backendChild = null;
  });
}

function stopBackend(): void {
  const child = backendChild;
  if (!child) return;
  backendChild = null;
  backendKnownReady = false;
  try {
    child.kill("SIGTERM");
  } catch {
    // already gone
  }
  setTimeout(() => {
    if (child.exitCode === null) {
      try {
        child.kill("SIGKILL");
      } catch {
        // already gone
      }
    }
  }, 5000).unref();
}

function pingBackend(timeoutMs = 1000): Promise<boolean> {
  return new Promise((resolve) => {
    const target = new URL(`${BACKEND_URL}/healthz`);
    const lib = target.protocol === "https:" ? https : http;
    const req = lib.request(target, { method: "GET" }, (res) => {
      res.resume();
      resolve((res.statusCode ?? 500) < 500);
    });
    req.setTimeout(timeoutMs, () => req.destroy());
    req.on("error", () => resolve(false));
    req.end();
  });
}

let backendReadyInFlight: Promise<void> | null = null;

async function ensureBackendReady(timeoutMs = 120000): Promise<void> {
  if (!BACKEND_MANAGE) return;
  if (backendKnownReady && backendChild) return;
  if (backendReadyInFlight) return backendReadyInFlight;
  if (await pingBackend(800)) {
    backendKnownReady = true;
    return;
  }
  if (!backendChild) spawnBackend();
  backendReadyInFlight = (async () => {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (!backendChild && !shuttingDown) spawnBackend();
      await new Promise((resolve) => setTimeout(resolve, 300));
      if (await pingBackend(800)) {
        backendKnownReady = true;
        return;
      }
    }
    throw new Error(`Managed backend did not become ready at ${BACKEND_URL}`);
  })().finally(() => {
    backendReadyInFlight = null;
  });
  return backendReadyInFlight;
}

async function proxyWithRetry(
  method: string,
  url: string,
  headers: Record<string, string>,
  body?: string | Buffer,
): Promise<ProxyResult> {
  await ensureBackendReady();
  try {
    return await proxyRequest(method, url, headers, body);
  } catch (error) {
    if (!BACKEND_MANAGE) throw error;
    backendKnownReady = false;
    await ensureBackendReady();
    return await proxyRequest(method, url, headers, body);
  }
}

function headerValue(headers: http.IncomingHttpHeaders, name: string): string | undefined {
  const value = headers[name.toLowerCase()];
  if (Array.isArray(value)) return value[0];
  return value;
}

const app = new Hono();

app.get("/health", (c) => c.json({ ok: true }));

app.get("/api/backends", async (c) => {
  const target = new URL(`${BACKEND_URL}/backends`);
  const force = c.req.query("force_disable");
  if (force === "1" || force === "true") target.searchParams.set("force_disable", "1");
  try {
    const upstream = await proxyWithRetry(
      "GET",
      target.toString(),
      { accept: "application/json", "accept-encoding": "identity" },
    );
    return new Response(new Uint8Array(upstream.body), {
      status: upstream.status,
      headers: {
        "Content-Type": headerValue(upstream.headers, "content-type") ?? "application/json",
      },
    });
  } catch {
    return c.json({ detail: `Could not reach backend at ${BACKEND_URL}.` }, 502);
  }
});

function moderatePayload(raw: string): Response | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return Response.json({ detail: "Invalid JSON body." }, { status: 400 });
  }
  if (parsed && typeof parsed === "object") {
    const prompt = (parsed as { prompt?: unknown }).prompt;
    if (typeof prompt === "string" && filter.isProfane(prompt)) {
      return Response.json({ detail: MODERATION_REJECT_MESSAGE }, { status: 400 });
    }
  }
  return null;
}

app.post("/api/generate", async (c) => {
  const raw = await c.req.text();
  const rejected = moderatePayload(raw);
  if (rejected) return rejected;
  try {
    const upstream = await proxyWithRetry(
      "POST",
      `${BACKEND_URL}/generate`,
      {
        "content-type": "application/json",
        accept: "*/*",
        "accept-encoding": "identity",
      },
      raw,
    );
    const headers: Record<string, string> = {
      "Content-Type": headerValue(upstream.headers, "content-type") ?? "application/octet-stream",
    };
    const peak = headerValue(upstream.headers, "x-peak-memory-mb");
    const wall = headerValue(upstream.headers, "x-wall-seconds");
    if (peak) headers["X-Peak-Memory-MB"] = peak;
    if (wall) headers["X-Wall-Seconds"] = wall;
    return new Response(new Uint8Array(upstream.body), { status: upstream.status, headers });
  } catch {
    return c.json({ detail: `Could not reach backend at ${BACKEND_URL}.` }, 502);
  }
});

app.post("/api/generate/compare", async (c) => {
  const raw = await c.req.text();
  const rejected = moderatePayload(raw);
  if (rejected) return rejected;
  try {
    const upstream = await proxyWithRetry(
      "POST",
      `${BACKEND_URL}/generate/compare`,
      {
        "content-type": "application/json",
        accept: "*/*",
        "accept-encoding": "identity",
      },
      raw,
    );
    return new Response(new Uint8Array(upstream.body), {
      status: upstream.status,
      headers: {
        "Content-Type": headerValue(upstream.headers, "content-type") ?? "application/json",
      },
    });
  } catch {
    return c.json({ detail: `Could not reach backend at ${BACKEND_URL}.` }, 502);
  }
});

app.get("/api/model", async (c) => {
  try {
    const upstream = await proxyWithRetry(
      "GET",
      `${BACKEND_URL}/model`,
      { accept: "application/json", "accept-encoding": "identity" },
    );
    return new Response(new Uint8Array(upstream.body), {
      status: upstream.status,
      headers: {
        "Content-Type": headerValue(upstream.headers, "content-type") ?? "application/json",
      },
    });
  } catch {
    return c.json({ detail: `Could not reach backend at ${BACKEND_URL}.` }, 502);
  }
});

app.post("/api/model/download", async (c) => {
  try {
    const upstream = await proxyWithRetry(
      "POST",
      `${BACKEND_URL}/model/download`,
      { accept: "application/json", "accept-encoding": "identity" },
    );
    return new Response(new Uint8Array(upstream.body), {
      status: upstream.status,
      headers: {
        "Content-Type": headerValue(upstream.headers, "content-type") ?? "application/json",
      },
    });
  } catch {
    return c.json({ detail: `Could not reach backend at ${BACKEND_URL}.` }, 502);
  }
});

app.post("/api/model/cancel", async (c) => {
  try {
    const upstream = await proxyWithRetry(
      "POST",
      `${BACKEND_URL}/model/cancel`,
      { accept: "application/json", "accept-encoding": "identity" },
    );
    return new Response(new Uint8Array(upstream.body), {
      status: upstream.status,
      headers: {
        "Content-Type": headerValue(upstream.headers, "content-type") ?? "application/json",
      },
    });
  } catch {
    return c.json({ detail: `Could not reach backend at ${BACKEND_URL}.` }, 502);
  }
});

app.all("/api/*", (c) => c.json({ detail: "Not found." }, 404));

app.on(["GET", "HEAD"], "*", (c) => {
  let pathname: string;
  try {
    pathname = decodeURIComponent(new URL(c.req.url).pathname);
  } catch {
    return c.text("Not found", 404);
  }
  const rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
  let file = loadStatic(rel);
  if (!file) {
    // SPA fallback: extension-less paths resolve to index.html.
    if (path.extname(rel) === "") file = loadStatic("index.html");
    if (!file) return c.text("Not found", 404);
  }

  const acceptGzip = (c.req.header("accept-encoding") ?? "").includes("gzip");
  const headers: Record<string, string> = {
    "Content-Type": file.type,
    "Cache-Control": file.cacheControl,
    "Vary": "Accept-Encoding",
  };
  const payload = acceptGzip && file.gz ? file.gz : file.body;
  if (acceptGzip && file.gz) headers["Content-Encoding"] = "gzip";
  headers["Content-Length"] = String(payload.length);
  const body =
    c.req.method === "HEAD"
      ? null
      : (payload.buffer.slice(
          payload.byteOffset,
          payload.byteOffset + payload.byteLength,
        ) as ArrayBuffer);
  return new Response(body, { status: 200, headers });
});

function nodeRequestToWebRequest(req: IncomingMessage, body: Buffer | null): Request {
  const origin = `http://${req.headers.host || `${HOST}:${PORT}`}`;
  const url = new URL(req.url || "/", origin);
  const headers = new Headers();
  for (const [key, value] of Object.entries(req.headers)) {
    if (Array.isArray(value)) {
      for (const item of value) headers.append(key, item);
    } else if (value !== undefined) {
      headers.set(key, value);
    }
  }
  const init: RequestInit & { duplex?: "half" } = { method: req.method || "GET", headers };
  if (body && body.length > 0) {
    init.body = new Uint8Array(body);
    init.duplex = "half";
  }
  return new Request(url, init);
}

const server = createServer((req: IncomingMessage, res: ServerResponse) => {
  const chunks: Buffer[] = [];
  req.on("data", (chunk: Buffer) => chunks.push(chunk));
  req.on("end", async () => {
    try {
      const body = chunks.length > 0 ? Buffer.concat(chunks) : null;
      const request = nodeRequestToWebRequest(req, body);
      const response = await app.fetch(request);
      res.statusCode = response.status;
      response.headers.forEach((value, key) => {
        res.setHeader(key, value);
      });
      if (!response.body || req.method === "HEAD") {
        res.end();
        return;
      }
      const buffer = Buffer.from(await response.arrayBuffer());
      res.end(buffer);
    } catch (error) {
      console.error("request failed", error);
      if (!res.headersSent) {
        res.statusCode = 500;
        res.setHeader("Content-Type", "application/json");
      }
      res.end(JSON.stringify({ detail: "Internal server error." }));
    }
  });
});

spawnBackend();

server.listen(PORT, HOST, () => {
  console.log(
    `Prism Image Studio lite listening on http://${HOST}:${PORT} -> ${BACKEND_URL}` +
      (BACKEND_MANAGE ? ` (managing backend daemon with ${BACKEND_PYTHON || "unset python"})` : ""),
  );
});

function shutdown(): void {
  if (shuttingDown) return;
  shuttingDown = true;
  stopBackend();
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 10000).unref();
}

process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
process.on("SIGHUP", shutdown);
process.on("exit", () => {
  if (backendChild) {
    try {
      backendChild.kill("SIGTERM");
    } catch {
      // already gone
    }
  }
});
