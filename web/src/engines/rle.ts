// Run-length encoded Life patterns (docs/ALGORITHMS.md#rle).
export interface Pattern {
  height: number;
  width: number;
  /** Live cells as [row, col], sorted. */
  cells: [number, number][];
}

export function parseRle(text: string): Pattern {
  let declared = { w: 0, h: 0 };
  const body: string[] = [];
  for (const line of text.split(/\r?\n/)) {
    const s = line.trim();
    if (s.startsWith("#")) continue;
    const header = /^x\s*=\s*(\d+)\s*,\s*y\s*=\s*(\d+)/i.exec(s);
    if (header && body.length === 0) declared = { w: Number(header[1]), h: Number(header[2]) };
    else body.push(s);
  }
  const source = body.join("").replace(/\s+/g, "");
  const cells: [number, number][] = [];
  let row = 0;
  let col = 0;
  let count = "";
  let width = 0;
  let height = 0;
  let ended = false;
  for (const ch of source) {
    if (ch >= "0" && ch <= "9") {
      count += ch;
      continue;
    }
    const n = count === "" ? 1 : Number(count);
    if (ch === "!") {
      if (count !== "") throw new Error("RLE: run count before '!'");
      ended = true;
      break;
    }
    count = "";
    if (ch === "b" || ch === "o") {
      if (ch === "o") for (let i = 0; i < n; i++) cells.push([row, col + i]);
      col += n;
      width = Math.max(width, col);
      height = Math.max(height, row + 1);
    } else if (ch === "$") {
      row += n;
      col = 0;
    } else {
      throw new Error(`RLE: unknown character '${ch}'`);
    }
  }
  if (!ended) throw new Error("RLE: missing '!'");
  return { height: Math.max(declared.h, height), width: Math.max(declared.w, width), cells };
}
