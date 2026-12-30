// Elementary CA (docs/ALGORITHMS.md#eca).
import { randomBits } from "./rng.ts";

export type Boundary = "wrap" | "dead";

export function ecaTable(rule: number): Uint8Array {
  return Uint8Array.from({ length: 8 }, (_, i) => (rule >> i) & 1);
}

export function ecaStep(row: Uint8Array, table: Uint8Array, boundary: Boundary): Uint8Array {
  const w = row.length;
  const wrap = boundary === "wrap";
  const out = new Uint8Array(w);
  for (let x = 0; x < w; x++) {
    const l = x > 0 ? row[x - 1]! : wrap ? row[w - 1]! : 0;
    const r = x < w - 1 ? row[x + 1]! : wrap ? row[0]! : 0;
    out[x] = table[4 * l + 2 * row[x]! + r]!;
  }
  return out;
}

/** Returns `generations + 1` rows, the first being the initial row. */
export function ecaRun(initial: Uint8Array, rule: number, generations: number, boundary: Boundary): Uint8Array[] {
  const table = ecaTable(rule);
  const history = [initial];
  for (let t = 0; t < generations; t++) history.push(ecaStep(history[t]!, table, boundary));
  return history;
}

export function singleRow(width: number): Uint8Array {
  const row = new Uint8Array(width);
  row[Math.floor(width / 2)] = 1;
  return row;
}

export const randomRow = randomBits;

/** A user's 0/1 string, left-aligned and zero-padded (or cut) to the width. */
export function bitsRow(bits: string, width: number): Uint8Array {
  return Uint8Array.from({ length: width }, (_, i) => (bits[i] === "1" ? 1 : 0));
}
