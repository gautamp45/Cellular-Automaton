import { useMemo, useRef, useState } from "react";
import type { PageProps } from "../App.tsx";
import { paramsOf } from "../data/engines.ts";
import { useDatasets } from "../data/load.ts";
import { Explainer } from "../data/markdown.tsx";
import { dualRule, formatRule, lifeStep, parseRule, ruleCode, ruleLambda, type LifeRule } from "../engines/lifelike.ts";
import { fixedPoints, meanFieldMap } from "../engines/meanfield.ts";
import { randomBits } from "../engines/rng.ts";
import { parseRle } from "../engines/rle.ts";
import type { Boundary } from "../engines/eca.ts";
import type { EnginesSchema } from "../types/generated/engines.ts";
import type { LifelikePatternsSchema, Pattern } from "../types/generated/lifelike_patterns.ts";
import type { LifelikeRulesSchema } from "../types/generated/lifelike_rules.ts";
import { Fact, Loading, PageHead, Select, Slider, useTicker } from "../ui/common.tsx";
import { GridCanvas, paintBinary } from "../ui/GridCanvas.tsx";
import { Plot } from "../ui/Plot.tsx";

type Data = [EnginesSchema, LifelikeRulesSchema, LifelikePatternsSchema];

export function LifePage({ query }: PageProps) {
  const data = useDatasets<Data>("engines", "lifelike_rules", "lifelike_patterns");
  return (
    <>
      <PageHead kicker="Life-like automata" title="2D playground">
        A cell lives or dies by how many of its eight neighbours are alive. Draw on the grid, load a pattern, or
        change the rule while it runs.
      </PageHead>
      <Loading value={data}>{(d) => <Playground data={d} initialRule={query.get("rule")} />}</Loading>
      <Explainer slug="lifelike" />
    </>
  );
}

function safeRule(text: string | null | undefined): LifeRule | null {
  try {
    return text ? parseRule(text) : null;
  } catch {
    return null;
  }
}

function centred(pattern: Pattern, size: number): Uint8Array {
  const grid = new Uint8Array(size * size);
  const { height, width, cells } = parseRle(pattern.rle);
  const top = Math.floor((size - height) / 2);
  const left = Math.floor((size - width) / 2);
  for (const [r, c] of cells) grid[(top + r) * size + left + c] = 1;
  return grid;
}

function Playground({ data: [engines, rules, patterns], initialRule }: { data: Data; initialRule: string | null }) {
  const params = paramsOf(engines, "lifelike");
  const [rule, setRule] = useState<LifeRule>(
    () => safeRule(initialRule) ?? parseRule(params.rule!.default as string),
  );
  const [size, setSize] = useState(params.width!.default as number);
  const [boundary, setBoundary] = useState(params.boundary!.default as Boundary);
  const [density, setDensity] = useState(params.density!.default as number);
  const [seed, setSeed] = useState(params.seed!.default as number);
  const [fps, setFps] = useState(15);
  const [running, setRunning] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [world, setWorld] = useState(() => ({ grid: randomBits(size * size, density, seed), generation: 0 }));
  const [patternId, setPatternId] = useState(params.pattern!.default as string);
  const [text, setText] = useState<string | null>(null);
  const brush = useRef(1);

  const { grid, generation } = world;
  const rulestring = formatRule(rule);
  const named = rules.find((r) => r.rulestring === rulestring);
  const pattern = patterns.find((p) => p.id === patternId)!;
  const alive = grid.reduce((a, b) => a + b, 0);
  const dual = dualRule(rule);

  const step = () =>
    setWorld((w) => ({ grid: lifeStep(w.grid, size, size, rule, boundary), generation: w.generation + 1 }));
  useTicker(running, fps, step);

  const restart = (next: Uint8Array) => setWorld({ grid: next, generation: 0 });
  const randomize = (nextSeed = seed, nextDensity = density, n = size) =>
    restart(randomBits(n * n, nextDensity, nextSeed));

  const paint = (x: number, y: number, start: boolean) =>
    setWorld((w) => {
      const i = y * size + x;
      if (start) brush.current = w.grid[i] ? 0 : 1;
      if (w.grid[i] === brush.current) return w;
      const next = w.grid.slice();
      next[i] = brush.current;
      return { ...w, grid: next };
    });

  const loadPattern = () => {
    const r = safeRule(pattern.rule);
    if (r) setRule(r);
    setText(null);
    restart(centred(pattern, size));
  };

  const toggle = (i: number) => {
    const next = rule.slice();
    next[i] = next[i] ? 0 : 1;
    setRule(next);
    setText(null);
  };

  const switchToDual = () => {
    setRule(dual);
    setText(null);
    setWorld((w) => ({ ...w, grid: w.grid.map((c) => 1 - c) }));
  };

  return (
    <>
      <div className="workbench">
        <div className="stage">
          <GridCanvas
            width={size}
            height={size}
            draw={paintBinary(grid, [118, 228, 195])}
            onCell={paint}
            label="Life-like grid. Drag to draw or erase cells."
          />
          <div className="row">
            <button className="primary" onClick={() => setRunning(!running)}>{running ? "Pause" : "Run"}</button>
            <button onClick={step} disabled={running}>Step</button>
            <button onClick={() => { setSeed(seed + 1); randomize(seed + 1); }}>Randomize</button>
            <button onClick={() => restart(new Uint8Array(size * size))}>Clear</button>
            <span className="note mono" role="status">
              generation {generation} · {alive} alive · density {(alive / grid.length).toFixed(3)}
            </span>
          </div>
          <p className="note">Drag on the grid to draw. Starting on a live cell erases.</p>
        </div>

        <div className="panel">
          <Select
            label="Named rule"
            value={named?.id ?? ""}
            options={[...(named ? [] : [["", `Custom: ${rulestring}`] as [string, string]]), ...rules.map((r) => [r.id, `${r.name} (${r.rulestring})`] as [string, string])]}
            onChange={(id) => { const r = safeRule(rules.find((x) => x.id === id)?.rulestring); if (r) { setRule(r); setText(null); } }}
          />
          <label className="field">
            <span className="field-label">Rulestring</span>
            <input
              type="text"
              value={text ?? rulestring}
              spellCheck={false}
              aria-invalid={text !== null && !safeRule(text)}
              onChange={(e) => {
                setText(e.target.value);
                const r = safeRule(e.target.value);
                if (r) setRule(r);
              }}
              onBlur={() => setText(null)}
            />
          </label>
          {(["Birth", "Survive"] as const).map((label, s) => (
            <div className="toggles" key={label} role="group" aria-label={label}>
              <span>{label}</span>
              {[0, 1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
                <button key={n} aria-pressed={!!rule[9 * s + n]} aria-label={`${label} on ${n}`} onClick={() => toggle(9 * s + n)}>{n}</button>
              ))}
            </div>
          ))}
          {rule[0] ? <p className="note">This rule gives birth on 0 neighbours, so the empty background flashes every step.</p> : null}
          {named ? <p className="note">{named.description}</p> : null}
          <div className="row">
            <Select
              label="Pattern"
              value={patternId}
              options={patterns.map((p) => [p.id, p.name] as [string, string])}
              onChange={setPatternId}
            />
            <button onClick={loadPattern} style={{ alignSelf: "end" }}>Load pattern</button>
          </div>
          <p className="note">{pattern.description}</p>
          <div className="row">
            <Select label="Grid" value={String(size)} options={[["64", "64 × 64"], ["128", "128 × 128"], ["256", "256 × 256"]]}
              onChange={(v) => { setSize(Number(v)); randomize(seed, density, Number(v)); }} />
            <Select label="Boundary" value={boundary} options={params.boundary!.options as Boundary[]} onChange={setBoundary} />
          </div>
          <Slider label="Random density" value={density} min={0} max={1} step={0.01}
            onChange={(v) => { setDensity(v); randomize(seed, v); }} />
          <Slider label="Speed" value={fps} min={1} max={60} format={(v) => `${v} steps/s`} onChange={setFps} />
          <button onClick={switchToDual} disabled={boundary !== "wrap"}>Invert cells and switch to the dual rule</button>
          <p className="note">
            Dual: <span className="mono">{formatRule(dual)}</span>. On a wrapping grid, the inverted world under the
            dual rule is the exact negative of this one, step for step.
          </p>
        </div>
      </div>
      <MeanFieldPanel rule={rule} density={alive / grid.length} rules={rules} />
    </>
  );
}

function MeanFieldPanel({ rule, density, rules }: { rule: LifeRule; density: number; rules: LifelikeRulesSchema }) {
  const rulestring = formatRule(rule);
  const { curve, points } = useMemo(() => {
    const r = parseRule(rulestring);
    return {
      curve: Array.from({ length: 101 }, (_, i): [number, number] => [i / 100, meanFieldMap(r, i / 100)]),
      points: fixedPoints(r),
    };
  }, [rulestring]);
  // Cobweb: iterate the map from the density currently on the grid.
  const cobweb: [number, number][] = [[density, 0]];
  let rho = density;
  for (let i = 0; i < 25; i++) {
    const next = meanFieldMap(rule, rho);
    cobweb.push([rho, next], [next, next]);
    rho = next;
  }
  const named = rules.find((r) => r.rulestring === rulestring);
  const color = { stable: "var(--mint)", unstable: "var(--coral)", marginal: "var(--amber)" };
  return (
    <section className="cards">
      <div className="panel">
        <h2>Mean-field prediction</h2>
        <p className="note">
          If every cell were independent with density ρ, the next density would be f(ρ). The staircase iterates f from
          the density on the grid right now.
        </p>
        <Plot
          label="Mean-field map of the current rule"
          x={[0, 1]}
          y={[0, 1]}
          xLabel="density ρ"
          yLabel="next density f(ρ)"
          series={[
            { name: "f(ρ)", color: "var(--sky)", points: curve },
            { name: "f(ρ) = ρ", color: "var(--muted)", points: [[0, 0], [1, 1]], dashed: true },
            { name: "iteration", color: "var(--amber)", points: cobweb },
          ]}
        >
          {(sx, sy) => points.map((p) => (
            <circle key={p.rho} cx={sx(p.rho)} cy={sy(p.rho)} r={5} fill={color[p.stability]}>
              <title>{`ρ* = ${p.rho.toFixed(4)}, ${p.stability}`}</title>
            </circle>
          ))}
        </Plot>
      </div>
      <div className="panel">
        <h2>This rule</h2>
        <dl className="facts">
          <Fact label="Rulestring">{rulestring}</Fact>
          <Fact label="Rule code">{ruleCode(rule)}</Fact>
          <Fact label="Langton's λ">{ruleLambda(rule).toFixed(4)}</Fact>
          <Fact label="Self-dual">{formatRule(dualRule(rule)) === rulestring ? "yes" : "no"}</Fact>
        </dl>
        <h3>Fixed points of f</h3>
        <dl className="facts">
          {points.map((p) => (
            <Fact key={p.rho} label={p.stability}>ρ = {p.rho.toFixed(4)}</Fact>
          ))}
        </dl>
        {named?.mean_field ? (
          <p className="note">
            Measured for {named.name}: simulated long-run density {named.mean_field.simulated_density.toFixed(3)} on a
            127 × 127 torus.
          </p>
        ) : null}
        {!rule[0] ? <p><a href={`#/atlas?rule=${encodeURIComponent(rulestring)}`}>Find this rule in the atlas</a></p> : null}
      </div>
    </section>
  );
}
