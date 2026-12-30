// Generated from schema/nca_evaluation.schema.json by scripts/gen-types.mjs. Do not edit.

export type Family = "filter" | "loss" | "damage_training";
export type Comparisons = NcaComparison[];
export type Robustness = NcaRobustnessPoint[] | null;
export type Models = NcaModelEval[];

export interface NcaEvaluation {
  caveat: string;
  comparisons: Comparisons;
  format_version: 1;
  models: Models;
  protocol: NcaEvalProtocol;
}
export interface NcaComparison {
  a: string;
  b: string;
  cohens_d: number | null;
  family: Family;
  mean_diff: number;
  metric: string;
  n_pairs: number;
  p_holm: number;
  p_value: number;
  target: string;
}
export interface NcaModelEval {
  converged: boolean;
  curve: NcaCurve;
  id: string;
  mse_1000: Interval;
  mse_200: Interval;
  n_seeds: number;
  peak_after_damage: Interval;
  psnr_200: Interval;
  regen_defined: number;
  regen_recovered: number;
  regen_steps: Interval | null;
  robustness: Robustness;
  stability: Interval;
}
export interface NcaCurve {
  ci_high: number[];
  ci_low: number[];
  mean: number[];
  steps: number[];
}
export interface Interval {
  ci_high: number;
  ci_low: number;
  mean: number;
}
export interface NcaRobustnessPoint {
  fire_rate: number;
  mse_200: Interval;
}
export interface NcaEvalProtocol {
  converged_threshold: number;
  damage_at: number;
  damage_seed_offset: number;
  fire_rate: number;
  regen_rule: string;
  robustness_rates: number[];
  robustness_seeds: number;
  seeds: number;
  steps: number;
}
