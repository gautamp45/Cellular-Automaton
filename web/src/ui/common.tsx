import { useEffect, useRef, type ReactNode } from "react";
import type { Loaded } from "../data/load.ts";

export function Loading<T>({ value, children }: { value: Loaded<T>; children: (data: T) => ReactNode }) {
  if (value.state === "loading") return <p className="status" role="status">Loading data…</p>;
  if (value.state === "error") return <p className="status error" role="alert">{value.message}</p>;
  return <>{children(value.data)}</>;
}

export function PageHead({ kicker, title, children }: { kicker: string; title: string; children: ReactNode }) {
  return (
    <header className="page-head">
      <p className="kicker">{kicker}</p>
      <h1>{title}</h1>
      <p className="lede">{children}</p>
    </header>
  );
}

export function Slider(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  format?: (v: number) => string;
  onChange: (v: number) => void;
}) {
  const { label, value, format, onChange, ...range } = props;
  return (
    <label className="field">
      <span className="field-label">
        {label} <output>{format ? format(value) : value}</output>
      </span>
      <input type="range" {...range} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

export function Select<T extends string>(props: {
  label: string;
  value: T;
  options: readonly (T | [T, string])[];
  onChange: (v: T) => void;
}) {
  return (
    <label className="field">
      <span className="field-label">{props.label}</span>
      <select value={props.value} onChange={(e) => props.onChange(e.target.value as T)}>
        {props.options.map((o) => {
          const [v, text] = Array.isArray(o) ? o : [o, o];
          return <option key={v} value={v}>{text}</option>;
        })}
      </select>
    </label>
  );
}

export function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="fact">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

/** Calls `tick` at most `fps` times a second while `running`. */
export function useTicker(running: boolean, fps: number, tick: () => void): void {
  const latest = useRef(tick);
  latest.current = tick;
  useEffect(() => {
    if (!running) return;
    let frame = 0;
    let last = 0;
    const loop = (now: number) => {
      frame = requestAnimationFrame(loop);
      if (now - last < 1000 / fps - 4) return;
      last = now;
      latest.current();
    };
    frame = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(frame);
  }, [running, fps]);
}
