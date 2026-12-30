// Generated from schema/fixture.schema.json by scripts/gen-types.mjs. Do not edit.

export type Cases = {
  [k: string]: unknown;
}[];

/**
 * Generic golden-fixture container; ``cases`` items are engine-specific dicts.
 */
export interface Fixture {
  cases: Cases;
  description: string;
  engine: string;
  tolerance: number | null;
}
