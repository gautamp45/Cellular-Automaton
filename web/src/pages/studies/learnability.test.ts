// The learnability data may not exist yet, so the page is checked with made-up values that only live here.
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Results } from "./Learnability.tsx";
import { isLearnability, type LearnabilityCell, type LearnabilityResults } from "./learnability.ts";

const cell = (width: number): LearnabilityCell => ({
  init: "random",
  width,
  sigma: null,
  parameters: 11 * width + 1,
  n_seeds: 2,
  n_success: 1,
  success_rate: 0.5,
  ci_low: 0.1,
  ci_high: 0.9,
  median_steps_to_success: null,
  loss_curve: { median: [0.5, 0.25], q25: [0.4, 0.2], q75: [0.6, 0.3] },
});

const sample: LearnabilityResults = {
  protocol: { seeds: 2 },
  curve_steps: [0, 100],
  by_width: [cell(8), cell(4)],
  compiled_init: [{ ...cell(4), init: "compiled_noise", sigma: 0.1 }],
  planted_init: [],
};

describe("learnability results", () => {
  it("recognises the dataset and rejects anything else", () => {
    expect(isLearnability(sample)).toBe(true);
    for (const bad of [null, {}, [], { ...sample, by_width: 3 }]) expect(isLearnability(bad)).toBe(false);
  });
  it("renders widths, controls and no empty planted table", () => {
    const html = renderToStaticMarkup(createElement(Results, { data: sample }));
    expect(html).toContain("Success against width");
    expect(html).toContain("compiled solution plus noise");
    expect(html).not.toContain("Planted solution inside");
    expect(html).not.toContain("NaN");
  });
});
