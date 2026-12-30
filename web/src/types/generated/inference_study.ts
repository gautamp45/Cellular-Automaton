// Generated from schema/inference_study.schema.json by scripts/gen-types.mjs. Do not edit.

export type ByCluster = InferenceCluster[];
export type Cells = InferenceCell[];
export type Rules = InferenceRule[];

export interface InferenceStudy {
  by_cluster: ByCluster;
  cells: Cells;
  format_version: 1;
  protocol: InferenceProtocol;
  rules: Rules;
}
export interface InferenceCluster {
  cluster: number;
  identifiable_bits_mean: number;
  k: number;
  n_instances: number;
  success_rate: number;
}
/**
 * Gradient descent at one (k, eps): success rates over instances x restarts.
 */
export interface InferenceCell {
  best_ci_high: number;
  best_ci_low: number;
  best_of_restarts_rate: number;
  bit_error_rate: number;
  eps: number;
  exhaustive_seconds_mean: number;
  fit_seconds_mean: number;
  identifiable_bits_mean: number;
  k: number;
  n_instances: number;
  n_trials: number;
  success_ci_high: number;
  success_ci_low: number;
  success_rate: number;
}
export interface InferenceProtocol {
  density: number;
  eps_values: number[];
  grid: number;
  init: string;
  ks: number[];
  lr: number;
  n_rules: number;
  optimizer: string;
  restarts: number;
  seed: number;
  steps: number;
}
export interface InferenceRule {
  cluster: number;
  code: number;
  row: number;
  rulestring: string;
}
