// Generated from schema/lifelike_atlas_meta.schema.json by scripts/gen-types.mjs. Do not edit.

export type Catalog = LifeAtlasCatalogRow[];
export type Clusters = LifeAtlasCluster[];
export type Correlations = LifeAtlasCorrelation[];
export type EdgeOfChaos = LifeAtlasBin[];
export type KSelection = LifeAtlasKScore[];

export interface LifelikeAtlasMeta {
  catalog: Catalog;
  chosen_k: number;
  clusters: Clusters;
  correlations: Correlations;
  edge_of_chaos: EdgeOfChaos;
  embedding_components: number[][];
  embedding_features: string[];
  explained_variance: number[];
  format_version: 1;
  header_path: string;
  k_selection: KSelection;
  protocol: LifeAtlasProtocol;
}
export interface LifeAtlasCatalogRow {
  code: number;
  id: string;
  row: number | null;
}
export interface LifeAtlasCluster {
  centroid: Centroid;
  cluster: number;
  size: number;
}
export interface Centroid {
  [k: string]: number;
}
export interface LifeAtlasCorrelation {
  feature: string;
  spearman_with_lambda: number;
}
/**
 * One quantile bin of lambda in the edge-of-chaos analysis.
 */
export interface LifeAtlasBin {
  activity_median: number;
  activity_q1: number;
  activity_q3: number;
  compression_median: number;
  compression_q1: number;
  compression_q3: number;
  damage_median: number;
  damage_q1: number;
  damage_q3: number;
  lambda_hi: number;
  lambda_lo: number;
  n: number;
}
export interface LifeAtlasKScore {
  k: number;
  silhouette: number;
}
export interface LifeAtlasProtocol {
  density: number;
  grid: number;
  n_rows: number;
  row_key: string;
  seed: number;
  steps: number;
  window_start: number;
}
