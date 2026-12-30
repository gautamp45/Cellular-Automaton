// Generates TypeScript types from the exported JSON Schemas (web/public/data/schema).
// Run `npm run types` after the data contract changes; CI fails if the output is stale.
import { mkdir, readdir, rm, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { compileFromFile } from "json-schema-to-typescript";

const schemaDir = fileURLToPath(new URL("../public/data/schema/", import.meta.url));
const outDir = fileURLToPath(new URL("../src/types/generated/", import.meta.url));

await rm(outDir, { recursive: true, force: true });
await mkdir(outDir, { recursive: true });

const files = (await readdir(schemaDir)).filter((f) => f.endsWith(".schema.json")).sort();
for (const file of files) {
  const ts = await compileFromFile(`${schemaDir}${file}`, {
    bannerComment: `// Generated from schema/${file} by scripts/gen-types.mjs. Do not edit.`,
    additionalProperties: false,
    cwd: schemaDir,
  });
  await writeFile(`${outDir}${file.replace(".schema.json", ".ts")}`, ts);
}
console.log(`generated ${files.length} type files`);
