// De Bruijn transfer matrices for elementary rules (docs/ALGORITHMS.md#transfer-matrix).
import { ecaTable } from "./eca.ts";

/** Number of ring configurations that step to `y`: trace(M_y1 ... M_yN). */
export function preimageCount(rule: number, y: Uint8Array): bigint {
  const table = ecaTable(rule);
  let total = 0n;
  for (let start = 0; start < 4; start++) {
    let walks = [0n, 0n, 0n, 0n];
    walks[start] = 1n;
    for (const bit of y) {
      const next = [0n, 0n, 0n, 0n];
      for (let state = 0; state < 4; state++) {
        if (walks[state] === 0n) continue;
        for (let c = 0; c < 2; c++) {
          if (table[2 * state + c] === bit) next[2 * (state & 1) + c]! += walks[state]!;
        }
      }
      walks = next;
    }
    total += walks[start]!;
  }
  return total;
}

/** Ring configurations of `n` cells with no preimage: all 2^n minus the image of the step map. */
export function gardenOfEdenCount(rule: number, n: number): number {
  const table = ecaTable(rule);
  const size = 1 << n;
  const seen = new Uint8Array(size);
  let reached = 0;
  for (let x = 0; x < size; x++) {
    let y = 0;
    for (let i = 0; i < n; i++) {
      const l = (x >> ((i + n - 1) % n)) & 1;
      const c = (x >> i) & 1;
      const r = (x >> ((i + 1) % n)) & 1;
      y |= table[4 * l + 2 * c + r]! << i;
    }
    if (!seen[y]) {
      seen[y] = 1;
      reached++;
    }
  }
  return size - reached;
}

/** Surjective on the infinite line iff the subset construction never reaches the empty set. */
export function isSurjective(rule: number): boolean {
  const table = ecaTable(rule);
  const seen = new Set<number>([0b1111]);
  const queue = [0b1111];
  while (queue.length) {
    const set = queue.pop()!;
    for (let y = 0; y < 2; y++) {
      let next = 0;
      for (let state = 0; state < 4; state++) {
        if (!(set & (1 << state))) continue;
        for (let c = 0; c < 2; c++) if (table[2 * state + c] === y) next |= 1 << (2 * (state & 1) + c);
      }
      if (next === 0) return false;
      if (!seen.has(next)) {
        seen.add(next);
        queue.push(next);
      }
    }
  }
  return true;
}
