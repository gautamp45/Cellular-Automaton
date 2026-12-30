// Small SVG line chart with axes, bands and markers.
import type { ReactNode } from "react";

export interface Series {
  name: string;
  color: string;
  points: [number, number][];
  band?: [number, number, number][];
  dashed?: boolean;
  dots?: boolean;
}

export interface PlotProps {
  label: string;
  series: Series[];
  x: [number, number];
  y: [number, number];
  xLabel: string;
  yLabel: string;
  yLog?: boolean;
  xTicks?: number[];
  yTicks?: number[];
  format?: (v: number) => string;
  children?: (sx: (v: number) => number, sy: (v: number) => number) => ReactNode;
}

const W = 420;
const H = 280;
const M = { left: 52, right: 14, top: 12, bottom: 42 };
const short = (v: number) => (v !== 0 && Math.abs(v) < 0.01 ? v.toExponential(0) : String(Number(v.toFixed(3))));
const five = ([a, b]: [number, number]) => [0, 0.25, 0.5, 0.75, 1].map((t) => a + t * (b - a));

export function Plot(p: PlotProps) {
  const ty = (v: number) => (p.yLog ? Math.log10(Math.max(v, p.y[0])) : v);
  const sx = (v: number) => M.left + ((v - p.x[0]) / (p.x[1] - p.x[0])) * (W - M.left - M.right);
  const sy = (v: number) => H - M.bottom - ((ty(v) - ty(p.y[0])) / (ty(p.y[1]) - ty(p.y[0]))) * (H - M.top - M.bottom);
  const path = (points: [number, number][]) =>
    points.map(([x, y], i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join("");
  const format = p.format ?? short;
  return (
    <figure className="plot">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={p.label}>
        {(p.yTicks ?? five(p.y)).map((v) => (
          <g key={v}>
            <line className="gridline" x1={M.left} x2={W - M.right} y1={sy(v)} y2={sy(v)} />
            <text x={M.left - 6} y={sy(v) + 4} textAnchor="end">{format(v)}</text>
          </g>
        ))}
        {(p.xTicks ?? five(p.x)).map((v) => (
          <text key={v} x={sx(v)} y={H - M.bottom + 16} textAnchor="middle">{short(v)}</text>
        ))}
        <text x={(W + M.left) / 2} y={H - 6} textAnchor="middle">{p.xLabel}</text>
        <text transform={`translate(11 ${(H - M.bottom) / 2}) rotate(-90)`} textAnchor="middle">{p.yLabel}</text>
        {p.series.map((s) => (
          <g key={s.name}>
            {s.band ? (
              <path
                fill={s.color}
                opacity={0.18}
                d={`${path(s.band.map(([x, lo]) => [x, lo]))}${path([...s.band].reverse().map(([x, , hi]) => [x, hi])).replace("M", "L")}Z`}
              />
            ) : null}
            <path d={path(s.points)} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dashed ? "5 4" : undefined} />
            {s.dots ? s.points.map(([x, y]) => <circle key={x} cx={sx(x)} cy={sy(y)} r={3.5} fill={s.color} />) : null}
          </g>
        ))}
        {p.children?.(sx, sy)}
      </svg>
      <figcaption>
        {p.series.map((s) => (
          <span key={s.name}>
            <i style={{ background: s.color }} /> {s.name}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}
