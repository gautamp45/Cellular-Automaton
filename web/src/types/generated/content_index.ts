// Generated from schema/content_index.schema.json by scripts/gen-types.mjs. Do not edit.

export type ContentIndexSchema = ContentPage[];

export interface ContentPage {
  order: number;
  page: string;
  path: string;
  slug: string;
  title: string;
}
