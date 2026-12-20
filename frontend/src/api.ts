// Thin client for the LLM Lab backend. Everything heavy happens on the server.

export type Enc = { shape: number[]; dtype: "f32" | "u8"; b64: string; lo?: number; hi?: number };
export type Arr = { shape: number[]; data: Float32Array };

export function decode(e: Enc | null | undefined): Arr | null {
  if (!e) return null;
  const bin = atob(e.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  if (e.dtype === "u8") {
    const out = new Float32Array(bytes.length);
    const lo = e.lo ?? 0, hi = e.hi ?? 1;
    for (let i = 0; i < bytes.length; i++) out[i] = lo + (bytes[i] / 255) * (hi - lo);
    return { shape: e.shape, data: out };
  }
  return { shape: e.shape, data: new Float32Array(bytes.buffer) };
}

export class ApiError extends Error {}

async function handle(r: Response) {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      msg = j.detail || msg;
    } catch {}
    throw new ApiError(msg);
  }
  return r.json();
}

export const api = {
  async get<T = any>(path: string, params?: Record<string, any>): Promise<T> {
    const q = params
      ? "?" + Object.entries(params).filter(([, v]) => v !== undefined && v !== null).map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`).join("&")
      : "";
    return handle(await fetch(`/api${path}${q}`));
  },
  async post<T = any>(path: string, body?: any): Promise<T> {
    return handle(await fetch(`/api${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) }));
  },
  async del<T = any>(path: string): Promise<T> {
    return handle(await fetch(`/api${path}`, { method: "DELETE" }));
  },
  async stream(path: string, body: any, onLine: (o: any) => void) {
    const r = await fetch(`/api${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok || !r.body) throw new ApiError(`${r.status}`);
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (line) onLine(JSON.parse(line));
      }
    }
  },
};
