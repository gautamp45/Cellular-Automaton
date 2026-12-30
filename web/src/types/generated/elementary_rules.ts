// Generated from schema/elementary_rules.schema.json by scripts/gen-types.mjs. Do not edit.

export type ElementaryRulesSchema = ElementaryRule[];

export interface ElementaryRule {
  description: string;
  /**
   * @default null
   */
  equivalence_class?: number[] | null;
  /**
   * @default null
   */
  lambda?: number | null;
  name: string | null;
  /**
   * @default null
   */
  reversible?: boolean | null;
  rule: number;
  /**
   * @default null
   */
  surjective?: boolean | null;
  table: number[];
  /**
   * @default null
   */
  wolfram_class?: number | null;
}
