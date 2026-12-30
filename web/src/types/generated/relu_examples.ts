// Generated from schema/relu_examples.schema.json by scripts/gen-types.mjs. Do not edit.

export type Examples = ReluExample[];

export interface ReluExamples {
  construction: string;
  examples: Examples;
  format_version: 1;
  histogram: number[];
  mean_hidden_units: number;
}
export interface ReluExample {
  code: number;
  hidden_units: number;
  id: string;
  net: ReluNetModel;
  rulestring: string;
}
/**
 * ``out_bias + sum_i out_weights[i] * ReLU(v + biases[i])``, ``v = neighbours + centre/2``.
 */
export interface ReluNetModel {
  biases: number[];
  centre_weight: number;
  out_bias: number;
  out_weights: number[];
}
