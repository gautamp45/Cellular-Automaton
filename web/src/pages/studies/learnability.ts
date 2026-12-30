// Shape of the optional `learnability` dataset (schema/learnability.schema.json, added by plan phase P13).
// Written by hand because the page must build before that schema and its data exist.
export interface LearnabilityCell {
  init: "random" | "compiled_noise" | "planted";
  width: number;
  sigma: number | null;
  parameters: number;
  n_seeds: number;
  n_success: number;
  success_rate: number;
  ci_low: number;
  ci_high: number;
  median_steps_to_success: number | null;
  loss_curve: { median: number[]; q25: number[]; q75: number[] };
}

export interface LearnabilityResults {
  protocol: { seeds: number };
  curve_steps: number[];
  by_width: LearnabilityCell[];
  compiled_init: LearnabilityCell[];
  planted_init: LearnabilityCell[];
}

export function isLearnability(value: unknown): value is LearnabilityResults {
  const v = value as Partial<LearnabilityResults> | null;
  return !!v && !!v.protocol && [v.curve_steps, v.by_width, v.compiled_init, v.planted_init].every(Array.isArray);
}
