// Generated from schema/engines.schema.json by scripts/gen-types.mjs. Do not edit.

export type Dimensions = 1 | 2;
export type Id = "elementary" | "lifelike" | "lenia" | "nca";
export type Kind = "int" | "float" | "enum" | "bool" | "rulestring" | "bitstring" | "float_list" | "ref";
export type Params = ParamSpec[];
export type State = "binary" | "continuous" | "multichannel";
export type EnginesSchema = EngineSpec[];

export interface EngineSpec {
  algorithm_anchor: string;
  content_slug: string;
  dimensions: Dimensions;
  fixtures: string;
  id: Id;
  name: string;
  params: Params;
  state: State;
  summary: string;
}
export interface ParamSpec {
  default: number | string | boolean | number[] | null;
  description: string;
  kind: Kind;
  label: string;
  /**
   * @default null
   */
  max?: number | null;
  /**
   * @default null
   */
  min?: number | null;
  name: string;
  /**
   * @default null
   */
  options?: string[] | null;
  /**
   * @default null
   */
  ref?: string | null;
  /**
   * @default null
   */
  step?: number | null;
  /**
   * @default null
   */
  unit?: string | null;
}
