// Rule 90 from a single cell, by Lucas' theorem (docs/ALGORITHMS.md#lucas). Valid for t <= width / 2.
export function rule90Row(t: number, width: number): Uint8Array {
  const centre = Math.floor(width / 2);
  return Uint8Array.from({ length: width }, (_, i) => {
    const x = i - centre;
    if (Math.abs(x) > t || (t + x) % 2 !== 0) return 0;
    const k = (t + x) / 2;
    return (k & (t - k)) === 0 ? 1 : 0;
  });
}
