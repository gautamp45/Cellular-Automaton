// Bayesian rule inference from observed transitions (docs/ALGORITHMS.md#bayes-inference).
import type { Boundary } from "./eca.ts";
import { neighbourCounts, type LifeRule } from "./lifelike.ts";

/** Both arrays are indexed like a rule table: 9 * state + neighbour count. */
export interface Counts {
  total: Uint32Array;
  ones: Uint32Array;
}

export function countTransitions(
  pairs: [Uint8Array, Uint8Array][],
  h: number,
  w: number,
  boundary: Boundary,
): Counts {
  const total = new Uint32Array(18);
  const ones = new Uint32Array(18);
  for (const [x0, x1] of pairs) {
    const counts = neighbourCounts(x0, h, w, boundary);
    for (let i = 0; i < x0.length; i++) {
      const entry = 9 * x0[i]! + counts[i]!;
      total[entry]!++;
      ones[entry]! += x1[i]!;
    }
  }
  return { total, ones };
}

/** P(entry = 1). Returns null when noise-free data contradicts every life-like rule. */
export function posterior({ total, ones }: Counts, eps: number): Float64Array | null {
  const p = new Float64Array(18);
  for (let i = 0; i < 18; i++) {
    const k1 = ones[i]!;
    const k0 = total[i]! - k1;
    if (eps === 0) {
      if (k1 > 0 && k0 > 0) return null;
      p[i] = k1 > 0 ? 1 : k0 > 0 ? 0 : 0.5;
    } else {
      p[i] = 0.5 * (1 + Math.tanh(((k1 - k0) * Math.log((1 - eps) / eps)) / 2));
    }
  }
  return p;
}

export function mapRule(p: Float64Array): LifeRule {
  return Uint8Array.from(p, (v) => (v > 0.5 ? 1 : 0));
}

/** Entries at exactly 1/2, as [state, count]. */
export function unidentified(p: Float64Array): [number, number][] {
  const out: [number, number][] = [];
  p.forEach((v, i) => {
    if (v === 0.5) out.push([Math.floor(i / 9), i % 9]);
  });
  return out;
}
