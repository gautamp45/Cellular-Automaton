// Generated from schema/eca_atlas.schema.json by scripts/gen-types.mjs. Do not edit.

export type Assignments = EcaAssignment[];
export type Summary = EcaClusterSummary[];
export type Clusterings = EcaClustering[];
export type Features = EcaFeature[];
export type KSelection = EcaKScore[];
export type Rows = EcaAtlasRow[];

export interface EcaAtlas {
  chosen_k: number;
  clusterings: Clusterings;
  embedding: EcaEmbedding;
  features: Features;
  format_version: 1;
  k_selection: KSelection;
  protocol: EcaProtocol;
  rows: Rows;
}
export interface EcaClustering {
  contingency: EcaContingency;
  k: number;
  silhouette: number;
  summary: Summary;
}
export interface EcaContingency {
  assignments: Assignments;
  classes: number[];
  clusters: number[];
  counts: number[][];
}
export interface EcaAssignment {
  cluster: number;
  rule: number;
  wolfram_class: number;
}
export interface EcaClusterSummary {
  centroid: Centroid;
  cluster: number;
  example_rules: number[];
  size: number;
}
export interface Centroid {
  [k: string]: number;
}
export interface EcaEmbedding {
  components: number[][];
  explained_variance: number[];
  features: string[];
}
export interface EcaFeature {
  description: string;
  name: string;
  symmetry_invariant: boolean;
  unit: string | null;
}
export interface EcaKScore {
  k: number;
  silhouette: number;
}
export interface EcaProtocol {
  max_period: number;
  seed: number;
  steps: number;
  trials: number;
  width: number;
  window_start: number;
}
export interface EcaAtlasRow {
  activity: number;
  block_entropy: number;
  cluster: number;
  cluster_k4: number;
  compression: number;
  damage: number;
  density: number;
  pca_x: number;
  pca_y: number;
  period: number;
  rule: number;
}
