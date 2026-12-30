// Control ranges and defaults come from engines.json, not from the UI code.
import type { EnginesSchema, ParamSpec } from "../types/generated/engines.ts";

export function paramsOf(engines: EnginesSchema, engineId: string): Record<string, ParamSpec> {
  const engine = engines.find((e) => e.id === engineId);
  if (!engine) throw new Error(`Unknown engine ${engineId}`);
  return Object.fromEntries(engine.params.map((p) => [p.name, p]));
}
