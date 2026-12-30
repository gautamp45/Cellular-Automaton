// The "cabin" binary table format (docs/DATA_CONTRACT.md).
import type { BinaryTableHeader } from "../types/generated/binary_table_header.ts";

export interface Table {
  rows: number;
  columns: Record<string, ArrayLike<number> & { [i: number]: number }>;
}

export function decodeCabin(header: BinaryTableHeader, buffer: ArrayBuffer): Table {
  const typed = { uint8: Uint8Array, uint16: Uint16Array, float32: Float32Array };
  const columns: Table["columns"] = {};
  for (const c of header.columns) {
    const raw = new typed[c.dtype](buffer, c.offset, header.rows);
    if (c.scale == null) {
      columns[c.name] = raw;
      continue;
    }
    const out = new Float64Array(header.rows);
    for (let i = 0; i < header.rows; i++) out[i] = c.zero! + c.scale * raw[i]!;
    columns[c.name] = out;
  }
  return { rows: header.rows, columns };
}
