// Parity tests: every browser engine must reproduce the Python reference's golden fixtures
// (web/public/data/fixtures). The fixtures are generated data: fix the engine, never the fixture.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { BinaryTableHeaderSchema } from "../types/generated/binary_table_header.ts";
import type { NcaWeightsSchema } from "../types/generated/nca_weights.ts";
import { countTransitions, mapRule, posterior, unidentified } from "./bayes.ts";
import { decodeCabin } from "./cabin.ts";
import { ecaRun, randomRow, singleRow } from "./eca.ts";
import { leniaRun, parseLeniaCells } from "./lenia.ts";
import { codeFromRulestring, dualRule, formatRule, lifeStep, parseRule, ruleFromCode, ruleLambda } from "./lifelike.ts";
import { rule90Row } from "./lucas.ts";
import { fixedPoints, meanFieldMap } from "./meanfield.ts";
import { hiddenActivations, loadNca, ncaSeed, ncaStep } from "./nca.ts";
import { applyRelu, compileRule } from "./relu.ts";
import { parseRle } from "./rle.ts";
import { decodeTensor, type Tensor } from "./tensor.ts";
import { gardenOfEdenCount, isSurjective, preimageCount } from "./transfer.ts";

const DATA = new URL("../../public/data/", import.meta.url);
const json = <T = any>(path: string): T => JSON.parse(readFileSync(new URL(path, DATA), "utf8")) as T;
const fixture = (name: string) => json<{ tolerance: number | null; cases: any[] }>(`fixtures/${name}.json`);

const bits = (s: string) => Uint8Array.from(s, (c) => (c === "1" ? 1 : 0));
const str = (a: Uint8Array) => a.join("");
const grid = (rows: string[]) => ({ h: rows.length, w: rows[0]!.length, cells: bits(rows.join("")) });
const rows = (cells: Uint8Array, h: number, w: number) =>
  Array.from({ length: h }, (_, y) => str(cells.subarray(y * w, (y + 1) * w)));

function maxDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i]! - b[i]!);
    if (!(d <= m)) m = d; // NaN propagates
  }
  return m;
}

describe("elementary CA", () => {
  const { cases } = fixture("elementary");
  it.each(cases)("rule $rule $boundary $init", (c) => {
    const history = ecaRun(bits(c.initial), c.rule, c.rows.length - 1, c.boundary);
    expect(history.map(str)).toEqual(c.rows);
  });
  it("builds initial rows", () => {
    expect(str(singleRow(5))).toBe("00100");
    expect(str(randomRow(64, 0, 1))).toBe("0".repeat(64));
    expect(str(randomRow(64, 1, 1))).toBe("1".repeat(64));
    expect(str(randomRow(64, 0.5, 7))).toBe(str(randomRow(64, 0.5, 7)));
  });
});

describe("life-like CA", () => {
  const { cases } = fixture("lifelike");
  it.each(cases)("$name", (c) => {
    const { h, w, cells } = grid(c.initial);
    const rule = parseRule(c.rule);
    let state: Uint8Array = cells;
    for (let t = 0; t < c.steps; t++) state = lifeStep(state, h, w, rule, c.boundary);
    expect(rows(state, h, w)).toEqual(c.expected);
  });
  it("parses rulestrings like the reference", () => {
    for (const s of ["B3/S23", "b3s23", "S23/B3"]) expect(formatRule(parseRule(s))).toBe("B3/S23");
    expect(formatRule(parseRule("B2/S"))).toBe("B2/S");
    for (const bad of ["23/3", "B9/S23", "hello", ""]) expect(() => parseRule(bad)).toThrow();
  });
  it("agrees with the exported rule codes and tables", () => {
    for (const r of json<any[]>("lifelike/rules.json")) {
      const rule = parseRule(r.rulestring);
      expect(codeFromRulestring(r.rulestring)).toBe(r.code);
      expect(formatRule(ruleFromCode(r.code))).toBe(r.rulestring);
      expect([Array.from(rule.slice(0, 9)), Array.from(rule.slice(9))]).toEqual(r.table);
    }
  });
});

describe("RLE", () => {
  it.each(fixture("rle").cases)("$name", (c) => {
    const p = parseRle(c.rle);
    expect([p.height, p.width]).toEqual([c.height, c.width]);
    expect(p.cells).toEqual(c.cells);
  });
  it("rejects malformed bodies", () => {
    for (const bad of ["bo$2bo$3o", "3!", "bxo!"]) expect(() => parseRle(bad)).toThrow();
  });
});

describe("Lenia", () => {
  const { tolerance, cases } = fixture("lenia");
  const orbium = cases.find((c) => c.name === "orbium");
  it("orbium matches within tolerance", () => {
    const init = orbium.initial as Tensor;
    const [h, w] = init.shape as [number, number];
    const states = leniaRun(decodeTensor(init), h, w, orbium.params, orbium.steps.at(-1));
    const expected = decodeTensor(orbium.states as Tensor);
    orbium.steps.forEach((t: number, i: number) => {
      const slice = expected.subarray(i * h * w, (i + 1) * h * w);
      expect(maxDiff(states[t]!, slice)).toBeLessThanOrEqual(orbium.tolerance ?? tolerance ?? 1e-5);
    });
  });
  it("decodes the Orbium preset into the fixture's initial state", () => {
    const preset = json<any[]>("lenia/presets.json").find((p) => p.id === "o2u");
    const p = parseLeniaCells(preset.cells_rle);
    expect([p.h, p.w]).toEqual([preset.height, preset.width]);
    const [h, w] = orbium.initial.shape as [number, number];
    const full = new Float32Array(h * w);
    const [top, left] = orbium.origin as [number, number];
    for (let y = 0; y < p.h; y++) full.set(p.data.subarray(y * p.w, (y + 1) * p.w), (top + y) * w + left);
    expect(maxDiff(full, decodeTensor(orbium.initial))).toBeLessThan(1e-7);
  });
  it("Life as a Lenia is exact", () => {
    const c = cases.find((x) => x.name === "life_as_lenia");
    const { h, w, cells } = grid(c.initial);
    const states = leniaRun(Float32Array.from(cells), h, w, c.params, c.steps);
    expect(rows(Uint8Array.from(states[c.steps]!), h, w)).toEqual(c.expected);
  });
});

describe("neural CA", () => {
  const { tolerance, cases } = fixture("nca");
  const c = cases[0];
  const model = loadNca(json<NcaWeightsSchema>(`nca/weights/${c.model_id}.json`));
  const size = model.gridSize + 2 * model.padding;

  it("grows the seed like the reference and exposes hidden activations", () => {
    let x = ncaSeed(model, size);
    const expected = decodeTensor(c.states as Tensor);
    const n = x.length;
    let checked = 0;
    for (let t = 1; t <= c.steps.at(-1); t++) {
      x = ncaStep(model, x, size, size, c.fire_rate);
      const i = c.steps.indexOf(t);
      if (i >= 0) {
        expect(maxDiff(x, expected.subarray(i * n, (i + 1) * n))).toBeLessThanOrEqual(tolerance!);
        checked++;
      }
      if (t === c.hidden_state_step) {
        const h = hiddenActivations(model, x, size, size);
        expect(maxDiff(h, decodeTensor(c.hidden_activations))).toBeLessThanOrEqual(tolerance!);
      }
    }
    expect(checked).toBe(c.steps.length);
  });
});

describe("elementary theory", () => {
  const { cases } = fixture("elementary_math");
  it.each(cases)("$kind #%#", (c) => {
    if (c.kind === "preimage_count") expect(preimageCount(c.rule, bits(c.config))).toBe(BigInt(c.count));
    else if (c.kind === "garden_of_eden") expect(gardenOfEdenCount(c.rule, c.n)).toBe(c.count);
    else {
      expect(c.kind).toBe("rule90_closed_form");
      expect(c.rows.map((_: string, t: number) => str(rule90Row(t, c.width)))).toEqual(c.rows);
    }
  });
  it("finds the same 30 surjective rules as the export", () => {
    const exported = json<any[]>("elementary/rules.json");
    expect(exported.map((r) => isSurjective(r.rule))).toEqual(exported.map((r) => r.surjective));
  });
});

describe("life-like theory", () => {
  const { tolerance, cases } = fixture("lifelike_math");
  it.each(cases)("$kind $rule", (c) => {
    const rule = parseRule(c.rule);
    if (c.kind === "dual") {
      const dual = dualRule(rule);
      expect(formatRule(dual)).toBe(c.dual);
      expect(formatRule(dual) === formatRule(rule)).toBe(c.self_dual);
      expect(ruleLambda(rule)).toBeCloseTo(c.lambda, 12);
    } else {
      for (const { rho, f } of c.map) expect(Math.abs(meanFieldMap(rule, rho) - f)).toBeLessThanOrEqual(tolerance!);
      const got = fixedPoints(rule);
      expect(got.map((p) => p.stability)).toEqual(c.fixed_points.map((p: any) => p.stability));
      // fixed points are exported rounded to 6 decimals
      got.forEach((p, i) => expect(p.rho).toBeCloseTo(c.fixed_points[i].rho, 5));
    }
  });
});

describe("inference", () => {
  const { tolerance, cases } = fixture("inference");
  it.each(cases.filter((c) => c.kind === "bayes"))("bayes: $name", (c) => {
    const a = grid(c.x0);
    const b = grid(c.x1);
    const counts = countTransitions([[a.cells, b.cells]], a.h, a.w, "wrap");
    expect([Array.from(counts.total.slice(0, 9)), Array.from(counts.total.slice(9))]).toEqual(c.counts);
    expect([Array.from(counts.ones.slice(0, 9)), Array.from(counts.ones.slice(9))]).toEqual(c.ones);
    const p = posterior(counts, c.eps);
    expect(maxDiff(p!, c.p_one.flat())).toBeLessThanOrEqual(tolerance!);
    expect(formatRule(mapRule(p!))).toBe(c.map_rule);
    expect(unidentified(p!)).toEqual(c.unidentified);
  });
  it("reports contradictory noise-free data", () => {
    const a = new Uint8Array(16);
    const b = new Uint8Array(16);
    b[0] = 1;
    expect(posterior(countTransitions([[a, b]], 4, 4, "wrap"), 0)).toBeNull();
  });
  it.each(cases.filter((c) => c.kind === "relu"))("relu: $rule", (c) => {
    const { h, w, cells } = grid(c.initial);
    const net = compileRule(parseRule(c.rule));
    expect(net.biases.length).toBe(c.hidden_units);
    expect(rows(applyRelu(net, cells, h, w, "wrap"), h, w)).toEqual(c.expected);
  });
  it("matches the exported hidden-unit histogram over all 2^18 rules", () => {
    const data = json("inference/relu_examples.json");
    const hist = new Array(18).fill(0);
    for (let code = 0; code < 1 << 18; code++) hist[compileRule(ruleFromCode(code)).biases.length]++;
    expect(hist).toEqual(data.histogram);
  });
});

describe("binary atlas", () => {
  it("decodes the cabin file", () => {
    const header = json<BinaryTableHeaderSchema>("lifelike/atlas.header.json");
    const file = readFileSync(new URL("lifelike/atlas.bin", DATA));
    const table = decodeCabin(header, file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
    expect(table.rows).toBe(131072);
    expect(Object.keys(table.columns)).toHaveLength(11);
    const life = codeFromRulestring("B3/S23") >> 1;
    expect(table.columns.is_catalog![life]).toBe(1);
    expect(table.columns.density![life]).toBeGreaterThan(0.03);
    expect(table.columns.density![life]).toBeLessThan(0.12);
  });
});
