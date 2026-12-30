// Generated from schema/lenia_presets.schema.json by scripts/gen-types.mjs. Do not edit.

export type Growth = "gaussian" | "life_step";
export type KernelCore = "exp_bump" | "life_box";
export type LeniaPresetsSchema = LeniaPreset[];

export interface LeniaPreset {
  R: number;
  T: number;
  cells_rle: string | null;
  growth: Growth;
  height: number | null;
  id: string;
  kernel_core: KernelCore;
  mu: number;
  name: string;
  peaks: number[];
  sigma: number;
  source: string;
  width: number | null;
}
