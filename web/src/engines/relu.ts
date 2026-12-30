// Exact ReLU network for any life-like rule (docs/ALGORITHMS.md#relu-compiler).
import type { Boundary } from "./eca.ts";
import { neighbourCounts, type LifeRule } from "./lifelike.ts";

export interface ReluNet {
  centre_weight: number;
  biases: number[];
  out_weights: number[];
  out_bias: number;
}

/** The table entry for v = k / 2: even k is birth on k/2, odd k survival on (k-1)/2. */
export const entryAt = (rule: LifeRule, k: number): number => rule[9 * (k & 1) + (k >> 1)]!;

export function compileRule(rule: LifeRule): ReluNet {
  const biases: number[] = [];
  const out_weights: number[] = [];
  let slope = 0;
  for (let j = 0; j <= 16; j++) {
    const next = (entryAt(rule, j + 1) - entryAt(rule, j)) / 0.5;
    const c = next - slope;
    slope = next;
    if (c !== 0) {
      biases.push(0 - j / 2);
      out_weights.push(c);
    }
  }
  return { centre_weight: 0.5, biases, out_weights, out_bias: entryAt(rule, 0) };
}

export function evaluateRelu(net: ReluNet, v: number): { units: number[]; out: number } {
  const units = net.biases.map((b) => Math.max(0, v + b));
  const out = units.reduce((sum, a, i) => sum + net.out_weights[i]! * a, net.out_bias);
  return { units, out };
}

export function applyRelu(net: ReluNet, grid: Uint8Array, h: number, w: number, boundary: Boundary): Uint8Array {
  const counts = neighbourCounts(grid, h, w, boundary);
  return Uint8Array.from(counts, (n, i) => evaluateRelu(net, n + net.centre_weight * grid[i]!).out);
}
