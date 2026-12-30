// Life-like (outer-totalistic Moore) CA: docs/ALGORITHMS.md#lifelike, #rule-code, #duality.
import type { Boundary } from "./eca.ts";

/** Lookup table of 18 entries: `rule[9 * state + count]` is the next state. */
export type LifeRule = Uint8Array;

export function parseRule(text: string): LifeRule {
  const s = text.trim().toUpperCase();
  const bs = /^B([0-8]*)\/?S([0-8]*)$/.exec(s);
  const sb = /^S([0-8]*)\/?B([0-8]*)$/.exec(s);
  const birth = bs ? bs[1]! : sb?.[2];
  const survive = bs ? bs[2]! : sb?.[1];
  if (birth === undefined || survive === undefined) throw new Error(`Not a B/S rulestring: ${text}`);
  const rule = new Uint8Array(18);
  for (const d of birth) rule[Number(d)] = 1;
  for (const d of survive) rule[9 + Number(d)] = 1;
  return rule;
}

export function formatRule(rule: LifeRule): string {
  const digits = (offset: number) => [0, 1, 2, 3, 4, 5, 6, 7, 8].filter((n) => rule[offset + n]).join("");
  return `B${digits(0)}/S${digits(9)}`;
}

/** Bit n is "birth on n", bit 9 + n is "survival on n"; this matches the table layout. */
export function ruleCode(rule: LifeRule): number {
  let code = 0;
  for (let i = 0; i < 18; i++) if (rule[i]) code |= 1 << i;
  return code;
}

export function ruleFromCode(code: number): LifeRule {
  return Uint8Array.from({ length: 18 }, (_, i) => (code >> i) & 1);
}

export const codeFromRulestring = (text: string): number => ruleCode(parseRule(text));

/** Count of live Moore neighbours (centre excluded) for every cell. */
export function neighbourCounts(
  grid: Uint8Array,
  h: number,
  w: number,
  boundary: Boundary,
  out: Uint8Array = new Uint8Array(h * w),
): Uint8Array {
  const wrap = boundary === "wrap";
  for (let y = 0; y < h; y++) {
    const up = y > 0 ? (y - 1) * w : wrap ? (h - 1) * w : -1;
    const down = y < h - 1 ? (y + 1) * w : wrap ? 0 : -1;
    const mid = y * w;
    for (let x = 0; x < w; x++) {
      const l = x > 0 ? x - 1 : wrap ? w - 1 : -1;
      const r = x < w - 1 ? x + 1 : wrap ? 0 : -1;
      let n = 0;
      if (up >= 0) n += (l >= 0 ? grid[up + l]! : 0) + grid[up + x]! + (r >= 0 ? grid[up + r]! : 0);
      n += (l >= 0 ? grid[mid + l]! : 0) + (r >= 0 ? grid[mid + r]! : 0);
      if (down >= 0) n += (l >= 0 ? grid[down + l]! : 0) + grid[down + x]! + (r >= 0 ? grid[down + r]! : 0);
      out[mid + x] = n;
    }
  }
  return out;
}

export function lifeStep(grid: Uint8Array, h: number, w: number, rule: LifeRule, boundary: Boundary): Uint8Array {
  const out = neighbourCounts(grid, h, w, boundary);
  for (let i = 0; i < out.length; i++) out[i] = rule[9 * grid[i]! + out[i]!]!;
  return out;
}

/** The rule obtained by swapping live and dead: B' = {8 - n : n not in S}, S' = {8 - n : n not in B}. */
export function dualRule(rule: LifeRule): LifeRule {
  const dual = new Uint8Array(18);
  for (let n = 0; n <= 8; n++) {
    dual[8 - n] = rule[9 + n] ? 0 : 1;
    dual[9 + 8 - n] = rule[n] ? 0 : 1;
  }
  return dual;
}

export const CHOOSE8 = [1, 8, 28, 56, 70, 56, 28, 8, 1];

/** Langton's lambda: share of the 512 neighbourhoods that map to a live cell. */
export function ruleLambda(rule: LifeRule): number {
  let live = 0;
  for (let n = 0; n <= 8; n++) live += CHOOSE8[n]! * (rule[n]! + rule[9 + n]!);
  return live / 512;
}
