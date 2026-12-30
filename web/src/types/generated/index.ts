// Generated from schema/index.schema.json by scripts/gen-types.mjs. Do not edit.

export type Datasets = DatasetRef[];

export interface Index {
  datasets: Datasets;
  format_version: 1;
  package_version: string;
}
export interface DatasetRef {
  bytes: number;
  description: string;
  format_version: number;
  id: string;
  path: string;
  produced_by: string;
  schema_path: string | null;
  sha256: string;
  title: string;
}
