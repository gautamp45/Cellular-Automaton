// Lenia (docs/ALGORITHMS.md#lenia). Direct summation over the kernel window on a torus.
export interface LeniaParams {
  growth: string;
  kernel_core: string;
  T: number;
  R?: number;
  mu?: number;
  sigma?: number;
  peaks?: number[];
}

export interface Kernel {
  /** Offsets and weights of the nonzero entries. */
  dy: Int32Array;
  dx: Int32Array;
  weight: Float64Array;
}

export function leniaKernel(params: LeniaParams): Kernel {
  const entries: [number, number, number][] = [];
  if (params.kernel_core === "life_box") {
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) if (dy || dx) entries.push([dy, dx, 1]);
  } else {
    const R = params.R!;
    const peaks = params.peaks!;
    let total = 0;
    for (let dy = -R; dy <= R; dy++) {
      for (let dx = -R; dx <= R; dx++) {
        const r = Math.sqrt(dy * dy + dx * dx) / R;
        if (r >= 1) continue;
        const br = peaks.length * r;
        const i = Math.floor(br);
        const q = br - i;
        if (q <= 0 || q >= 1) continue;
        const k = peaks[i]! * Math.exp(4 - 1 / (q * (1 - q)));
        if (k === 0) continue;
        total += k;
        entries.push([dy, dx, k]);
      }
    }
    for (const e of entries) e[2] /= total;
  }
  return {
    dy: Int32Array.from(entries, (e) => e[0]),
    dx: Int32Array.from(entries, (e) => e[1]),
    weight: Float64Array.from(entries, (e) => e[2]),
  };
}

function growth(u: number, params: LeniaParams): number {
  if (params.growth === "life_step") {
    const n = Math.round(u);
    return n === 3 ? 1 : n === 2 ? 0 : -1;
  }
  const z = (u - params.mu!) / params.sigma!;
  return 2 * Math.exp(-(z * z) / 2) - 1;
}

export function leniaStep(a: Float32Array, h: number, w: number, kernel: Kernel, params: LeniaParams): Float32Array {
  // Scatter from non-zero cells: creatures occupy a small part of the field.
  const u = new Float64Array(h * w);
  const { dy, dx, weight } = kernel;
  const n = weight.length;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = a[y * w + x]!;
      if (v === 0) continue;
      for (let k = 0; k < n; k++) {
        let ty = y - dy[k]!;
        let tx = x - dx[k]!;
        if (ty < 0) ty += h;
        else if (ty >= h) ty -= h;
        if (tx < 0) tx += w;
        else if (tx >= w) tx -= w;
        u[ty * w + tx]! += weight[k]! * v;
      }
    }
  }
  const out = new Float32Array(h * w);
  for (let i = 0; i < out.length; i++) {
    const next = a[i]! + growth(u[i]!, params) / params.T;
    out[i] = next < 0 ? 0 : next > 1 ? 1 : next;
  }
  return out;
}

/** Returns `steps + 1` states, the first being the initial one. */
export function leniaRun(a: Float32Array, h: number, w: number, params: LeniaParams, steps: number): Float32Array[] {
  const kernel = leniaKernel(params);
  const states = [a];
  for (let t = 0; t < steps; t++) states.push(leniaStep(states[t]!, h, w, kernel, params));
  return states;
}

/** Chan's multi-value RLE: '.', 'A'..'X', and two-character 'pA'..'yX', values in [0, 255]. */
export function parseLeniaCells(text: string): { h: number; w: number; data: Float32Array } {
  const rows: number[][] = [[]];
  const tokens = text.replace(/\s+/g, "").matchAll(/(\d*)([p-y]?[A-X]|\.|\$|!)/g);
  for (const [, count, token] of tokens) {
    if (token === "!") break;
    const n = count ? Number(count) : 1;
    if (token === "$") {
      for (let i = 0; i < n; i++) rows.push([]);
      continue;
    }
    let value = 0;
    if (token !== ".") {
      const letter = token!.charCodeAt(token!.length - 1) - 64;
      const prefix = token!.length === 2 ? token!.charCodeAt(0) - 111 : 0;
      value = prefix * 24 + letter;
    }
    for (let i = 0; i < n; i++) rows[rows.length - 1]!.push(value / 255);
  }
  const h = rows.length;
  const w = Math.max(...rows.map((r) => r.length));
  const data = new Float32Array(h * w);
  rows.forEach((r, y) => data.set(r, y * w));
  return { h, w, data };
}
