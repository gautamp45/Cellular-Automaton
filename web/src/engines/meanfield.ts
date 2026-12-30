// Mean-field density map of a life-like rule (docs/ALGORITHMS.md#mean-field).
import { CHOOSE8, type LifeRule } from "./lifelike.ts";

export type Stability = "stable" | "unstable" | "marginal";
export interface FixedPoint {
  rho: number;
  derivative: number;
  stability: Stability;
}

export function meanFieldMap(rule: LifeRule, rho: number): number {
  let born = 0;
  let survive = 0;
  for (let n = 0; n <= 8; n++) {
    if (!rule[n] && !rule[9 + n]) continue;
    const p = CHOOSE8[n]! * rho ** n * (1 - rho) ** (8 - n);
    born += rule[n]! * p;
    survive += rule[9 + n]! * p;
  }
  return rho * survive + (1 - rho) * born;
}

export function fixedPoints(rule: LifeRule): FixedPoint[] {
  const g = (rho: number) => meanFieldMap(rule, rho) - rho;
  const N = 20000;
  const roots: number[] = [];
  let prev = g(0);
  if (prev === 0) roots.push(0);
  for (let i = 1; i <= N; i++) {
    const x = i / N;
    const value = g(x);
    if (value === 0) roots.push(x);
    else if (prev !== 0 && prev < 0 !== value < 0) {
      let lo = (i - 1) / N;
      let hi = x;
      for (let k = 0; k < 60; k++) {
        const mid = (lo + hi) / 2;
        if (g(mid) < 0 === prev < 0) lo = mid;
        else hi = mid;
      }
      roots.push((lo + hi) / 2);
    }
    prev = value;
  }
  const merged: number[] = [];
  for (const r of roots) if (!merged.length || r - merged[merged.length - 1]! > 1e-3) merged.push(r);
  // An exact root at 1 wins over a numerical root within the merge distance of it.
  if (g(1) === 0 && merged[merged.length - 1] !== 1) merged[merged.length - 1] = 1;
  const h = 1e-6;
  return merged.map((rho) => {
    const lo = Math.max(0, rho - h);
    const hi = Math.min(1, rho + h);
    const derivative = (meanFieldMap(rule, hi) - meanFieldMap(rule, lo)) / (hi - lo);
    const slope = Math.abs(derivative);
    const stability: Stability = slope < 1 - 1e-3 ? "stable" : slope > 1 + 1e-3 ? "unstable" : "marginal";
    return { rho, derivative, stability };
  });
}
