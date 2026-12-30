// Generated from schema/lifelike_patterns.schema.json by scripts/gen-types.mjs. Do not edit.

export type Category = "still_life" | "oscillator" | "spaceship" | "methuselah" | "gun";
export type Cells = [number, number][];
export type LifelikePatternsSchema = Pattern[];

export interface Pattern {
  category: Category;
  cells: Cells;
  description: string;
  height: number;
  id: string;
  name: string;
  /**
   * @default null
   */
  period?: number | null;
  rle: string;
  rule: string;
  /**
   * @default null
   */
  velocity?: string | null;
  width: number;
}
