// A grid drawn one canvas pixel per cell and scaled up with crisp edges. Optional painting.
import { useEffect, useRef, type PointerEvent } from "react";

export type Rgb = [number, number, number];

export interface GridCanvasProps {
  width: number;
  height: number;
  /** Fills `rgba` (width * height * 4 bytes). */
  draw: (rgba: Uint8ClampedArray) => void;
  label: string;
  /** Called for each cell the pointer crosses while pressed. `start` marks the first one. */
  onCell?: (x: number, y: number, start: boolean) => void;
  className?: string;
}

export function GridCanvas({ width, height, draw, label, onCell, className }: GridCanvasProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const last = useRef<[number, number] | null>(null);

  useEffect(() => {
    const context = ref.current?.getContext("2d");
    if (!context) return;
    const image = context.createImageData(width, height);
    draw(image.data);
    context.putImageData(image, 0, 0);
  });

  const cellAt = (e: PointerEvent<HTMLCanvasElement>): [number, number] => {
    const box = e.currentTarget.getBoundingClientRect();
    const clamp = (v: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor(v * n)));
    return [clamp((e.clientX - box.left) / box.width, width), clamp((e.clientY - box.top) / box.height, height)];
  };

  return (
    <canvas
      ref={ref}
      width={width}
      height={height}
      className={`grid ${onCell ? "paintable" : ""} ${className ?? ""}`}
      // Cap the height without letterboxing, so pointer positions map straight onto cells.
      style={{ aspectRatio: `${width} / ${height}`, width: `min(100%, ${(76 * width) / height}vh)` }}
      aria-label={label}
      role="img"
      onPointerDown={
        onCell &&
        ((e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          last.current = cellAt(e);
          onCell(...last.current, true);
        })
      }
      onPointerMove={
        onCell &&
        ((e) => {
          if (!last.current) return;
          const [x, y] = cellAt(e);
          const [px, py] = last.current;
          // Fill the gap between pointer events so fast strokes stay continuous.
          const n = Math.max(Math.abs(x - px), Math.abs(y - py));
          for (let i = 1; i <= n; i++) {
            onCell(Math.round(px + ((x - px) * i) / n), Math.round(py + ((y - py) * i) / n), false);
          }
          last.current = [x, y];
        })
      }
      onPointerUp={onCell && (() => (last.current = null))}
      onPointerCancel={onCell && (() => (last.current = null))}
    />
  );
}

export function paintBinary(cells: ArrayLike<number>, on: Rgb, off: Rgb = [13, 16, 23]) {
  return (rgba: Uint8ClampedArray) => {
    for (let i = 0; i < cells.length; i++) {
      const c = cells[i] ? on : off;
      rgba[4 * i] = c[0];
      rgba[4 * i + 1] = c[1];
      rgba[4 * i + 2] = c[2];
      rgba[4 * i + 3] = 255;
    }
  };
}
