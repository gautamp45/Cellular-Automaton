// Generated from schema/nca_weights.schema.json by scripts/gen-types.mjs. Do not edit.

export interface NcaWeights {
  alive_threshold: number;
  alpha_channel: number;
  b1: Tensor;
  filter: string;
  fire_rate: number;
  format_version: 1;
  grid_size: number;
  hidden_channels: number;
  id: string;
  kernels: number[][][];
  n_channels: number;
  padding: number;
  perception_layout: string;
  w1: Tensor;
  w2: Tensor;
}
/**
 * A dense float32 array, little-endian, row-major, base64-encoded.
 */
export interface Tensor {
  b64: string;
  dtype: "float32-le";
  shape: number[];
}
