// Generated from schema/nca_models.schema.json by scripts/gen-types.mjs. Do not edit.

export type NcaModelsSchema = NcaModel[];

export interface NcaModel {
  animation_path: string | null;
  filter: string;
  fire_rate: number;
  grid_size: number;
  hidden_channels: number;
  id: string;
  isotropic: boolean;
  loss: string;
  /**
   * @default null
   */
  metrics?: NcaMetrics | null;
  n_channels: number;
  padding: number;
  target: string;
  target_path: string;
  trained_with_damage: boolean;
  weights_path: string;
}
export interface NcaMetrics {
  mse_1000: Interval;
  mse_200: Interval;
  n_seeds: number;
  regen_steps: Interval | null;
}
export interface Interval {
  ci_high: number;
  ci_low: number;
  mean: number;
}
