// Generated from schema/binary_table_header.schema.json by scripts/gen-types.mjs. Do not edit.

export type Dtype = "uint8" | "uint16" | "float32";
export type Columns = ColumnSpec[];

export interface BinaryTableHeader {
  bin_path: string;
  bin_sha256: string;
  columns: Columns;
  format: "cabin";
  row_key: string;
  rows: number;
  version: 1;
}
export interface ColumnSpec {
  description: string;
  dtype: Dtype;
  length: number;
  name: string;
  offset: number;
  /**
   * @default null
   */
  scale?: number | null;
  /**
   * @default null
   */
  unit?: string | null;
  /**
   * @default null
   */
  zero?: number | null;
}
