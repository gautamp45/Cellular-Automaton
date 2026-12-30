// Generated from schema/lifelike_rules.schema.json by scripts/gen-types.mjs. Do not edit.

export type Stability = "stable" | "unstable" | "marginal";
export type FixedPoints = FixedPoint[];
export type LifelikeRulesSchema = LifeLikeRule[];

export interface LifeLikeRule {
  code: number;
  description: string;
  /**
   * @default null
   */
  dual?: string | null;
  id: string;
  /**
   * @default null
   */
  lambda?: number | null;
  /**
   * @default null
   */
  mean_field?: MeanField | null;
  name: string;
  rulestring: string;
  /**
   * @default null
   */
  self_dual?: boolean | null;
  table: number[][];
  tags: string[];
}
export interface MeanField {
  correlation_gap: number;
  fixed_points: FixedPoints;
  simulated_density: number;
}
export interface FixedPoint {
  derivative: number;
  rho: number;
  stability: Stability;
}
