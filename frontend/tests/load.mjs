// Loads TypeScript sources through Vite's own SSR loader, so tests need no extra dependency.
import { createServer } from "vite";
import { fileURLToPath } from "node:url";
import path from "node:path";
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
// The store reads window/localStorage when it is first imported; give it harmless stand-ins.
globalThis.window ??= globalThis;
globalThis.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.matchMedia ??= () => ({ matches: false });
let server;
export async function load(file) {
  server ??= await createServer({ root, logLevel: "silent", server: { middlewareMode: true, hmr: false, watch: null }, appType: "custom", optimizeDeps: { noDiscovery: true } });
  return server.ssrLoadModule(file);
}
export const close = () => server?.close();
