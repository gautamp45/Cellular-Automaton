// Neural cellular automaton inference (docs/ALGORITHMS.md#nca), float32 state of shape (C, H, W).
import type { NcaWeights } from "../types/generated/nca_weights.ts";
import { decodeTensor } from "./tensor.ts";

export interface NcaNet {
  id: string;
  channels: number;
  hidden: number;
  gridSize: number;
  padding: number;
  fireRate: number;
  aliveThreshold: number;
  alphaChannel: number;
  kernels: number[][][];
  w1: Float32Array;
  b1: Float32Array;
  w2: Float32Array;
}

export function loadNca(w: NcaWeights): NcaNet {
  return {
    id: w.id,
    channels: w.n_channels,
    hidden: w.hidden_channels,
    gridSize: w.grid_size,
    padding: w.padding,
    fireRate: w.fire_rate,
    aliveThreshold: w.alive_threshold,
    alphaChannel: w.alpha_channel,
    kernels: w.kernels as number[][][],
    w1: decodeTensor(w.w1),
    b1: decodeTensor(w.b1),
    w2: decodeTensor(w.w2),
  };
}

export function ncaSeed(net: NcaNet, size: number): Float32Array {
  const x = new Float32Array(net.channels * size * size);
  const centre = Math.floor(size / 2) * size + Math.floor(size / 2);
  for (let c = net.alphaChannel; c < net.channels; c++) x[c * size * size + centre] = 1;
  return x;
}

/** 1 where the 3x3 neighbourhood (ignoring out-of-bounds cells) has alpha above the threshold. */
function aliveMask(net: NcaNet, x: Float32Array, h: number, w: number): Uint8Array {
  const out = new Uint8Array(h * w);
  const base = net.alphaChannel * h * w;
  for (let y = 0; y < h; y++) {
    for (let xx = 0; xx < w; xx++) {
      if (!(x[base + y * w + xx]! > net.aliveThreshold)) continue;
      for (let i = Math.max(0, y - 1); i <= Math.min(h - 1, y + 1); i++)
        for (let j = Math.max(0, xx - 1); j <= Math.min(w - 1, xx + 1); j++) out[i * w + j] = 1;
    }
  }
  return out;
}

/** Perception vector of one cell: index 3c + k, zero padding, cross-correlation. */
function perceive(net: NcaNet, x: Float32Array, h: number, w: number, y: number, xx: number, per: Float32Array): void {
  per.fill(0);
  for (let i = 0; i < 3; i++) {
    const sy = y + i - 1;
    if (sy < 0 || sy >= h) continue;
    for (let j = 0; j < 3; j++) {
      const sx = xx + j - 1;
      if (sx < 0 || sx >= w) continue;
      for (let c = 0; c < net.channels; c++) {
        const v = x[c * h * w + sy * w + sx]!;
        if (v === 0) continue;
        for (let k = 0; k < 3; k++) per[3 * c + k]! += net.kernels[k]![i]![j]! * v;
      }
    }
  }
}

function hiddenUnits(net: NcaNet, per: Float32Array, out: Float32Array): void {
  const inputs = per.length;
  for (let u = 0; u < net.hidden; u++) {
    let sum = net.b1[u]!;
    const offset = u * inputs;
    for (let i = 0; i < inputs; i++) sum += net.w1[offset + i]! * per[i]!;
    out[u] = sum > 0 ? sum : 0;
  }
}

/** `relu(w1 @ perceive(x) + b1)` with shape (hidden, H*W). */
export function hiddenActivations(net: NcaNet, x: Float32Array, h: number, w: number): Float32Array {
  const out = new Float32Array(net.hidden * h * w);
  const per = new Float32Array(3 * net.channels);
  const units = new Float32Array(net.hidden);
  for (let y = 0; y < h; y++) {
    for (let xx = 0; xx < w; xx++) {
      perceive(net, x, h, w, y, xx, per);
      hiddenUnits(net, per, units);
      for (let u = 0; u < net.hidden; u++) out[u * h * w + y * w + xx] = units[u]!;
    }
  }
  return out;
}

export function ncaStep(
  net: NcaNet,
  x: Float32Array,
  h: number,
  w: number,
  fireRate: number = net.fireRate,
  random: () => number = Math.random,
): Float32Array {
  const next = x.slice();
  const preAlive = aliveMask(net, x, h, w);
  const per = new Float32Array(3 * net.channels);
  const units = new Float32Array(net.hidden);
  for (let y = 0; y < h; y++) {
    for (let xx = 0; xx < w; xx++) {
      // One draw per cell, shared by all channels. A rate of 1 draws nothing.
      if (fireRate < 1 && !(random() <= fireRate)) continue;
      perceive(net, x, h, w, y, xx, per);
      hiddenUnits(net, per, units);
      for (let c = 0; c < net.channels; c++) {
        let delta = 0;
        const offset = c * net.hidden;
        for (let u = 0; u < net.hidden; u++) delta += net.w2[offset + u]! * units[u]!;
        next[c * h * w + y * w + xx]! += delta;
      }
    }
  }
  const postAlive = aliveMask(net, next, h, w);
  for (let i = 0; i < h * w; i++) {
    if (preAlive[i] && postAlive[i]) continue;
    for (let c = 0; c < net.channels; c++) next[c * h * w + i] = 0;
  }
  return next;
}

/** Zero all channels inside a disc; (cx, cy) and r are in the [-1, 1] range of the grid. */
export function ncaDamage(
  x: Float32Array,
  channels: number,
  size: number,
  cx: number,
  cy: number,
  r: number,
): Float32Array {
  const out = x.slice();
  const coord = (i: number) => -1 + (2 * i) / (size - 1);
  for (let y = 0; y < size; y++) {
    for (let xx = 0; xx < size; xx++) {
      if ((coord(xx) - cx) ** 2 + (coord(y) - cy) ** 2 >= r * r) continue;
      for (let c = 0; c < channels; c++) out[c * size * size + y * size + xx] = 0;
    }
  }
  return out;
}

/** Composite premultiplied RGBA over white, as RGBA bytes for a canvas. */
export function ncaToRgba(x: Float32Array, size: number, out: Uint8ClampedArray): void {
  const n = size * size;
  for (let i = 0; i < n; i++) {
    const alpha = Math.min(1, Math.max(0, x[3 * n + i]!));
    for (let c = 0; c < 3; c++) out[4 * i + c] = 255 * (1 - alpha + x[c * n + i]!);
    out[4 * i + 3] = 255;
  }
}
