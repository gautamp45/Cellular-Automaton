import { useState } from "react";
import { loadDataset, useLoad } from "../../data/load.ts";
import { Explainer } from "../../data/markdown.tsx";
import { Loading, Select } from "../../ui/common.tsx";
import { Plot } from "../../ui/Plot.tsx";
import { isLearnability, type LearnabilityCell, type LearnabilityResults } from "./learnability.ts";

export function Learnability() {
  const data = useLoad(() => loadDataset<unknown>("learnability"), "learnability");
  return (
    <>
      <Loading value={data}>
        {(raw) =>
          isLearnability(raw) ? (
            <Results data={raw} />
          ) : (
            <section className="panel">
              <h2>{raw === null ? "Not measured yet" : "Results in an unknown format"}</h2>
              <p>
                {raw === null
                  ? "This experiment has not been run for this copy of the data, so there are no results to show."
                  : "The results file does not match what this page expects."}
              </p>
              <p className="note">
                In the meantime, the <a href="#/studies?tab=relu">rule-as-network page</a> shows the exact network that
                computes Life, which is what training would have to find.
              </p>
            </section>
          )
        }
      </Loading>
      <Explainer slug="learnability" title={false} />
    </>
  );
}

const pct = (v: number) => `${Math.round(100 * v)}%`;
const INIT = { random: "random start", compiled_noise: "compiled solution plus noise", planted: "planted solution" };

export function Results({ data }: { data: LearnabilityResults }) {
  const cells = [...data.by_width].sort((a, b) => a.width - b.width);
  const [width, setWidth] = useState(String(cells[0]?.width ?? ""));
  const cell = cells.find((c) => String(c.width) === width) ?? cells[0];
  if (!cell) return <p className="status">The results file has no runs.</p>;
  const log = (w: number) => Math.log2(w);
  const { protocol, curve_steps: steps } = data;
  const top = Math.max(...cell.loss_curve.q75, 1e-3);
  return (
    <>
      <div className="cards">
        <section className="panel">
          <h2>Success against width</h2>
          <p className="note">
            Share of {protocol.seeds} seeds whose network is exactly right on the held-out boards, with 95% intervals.
            The horizontal axis is log scaled.
          </p>
          <Plot label="Success rate against hidden width" x={[log(cells[0]!.width), log(cells[cells.length - 1]!.width)]} y={[0, 1]}
            xTicks={[]} xLabel="hidden units" yLabel="success rate" format={pct}
            series={[{ name: "success", color: "var(--mint)", dots: true,
              points: cells.map((c): [number, number] => [log(c.width), c.success_rate]),
              band: cells.map((c): [number, number, number] => [log(c.width), c.ci_low, c.ci_high]) }]}>
            {(sx) => cells.map((c) => <text key={c.width} x={sx(log(c.width))} y={254} textAnchor="middle">{c.width}</text>)}
          </Plot>
        </section>
        <section className="panel">
          <h2>Loss while training</h2>
          <Select label="Hidden units" value={width} options={cells.map((c) => String(c.width))} onChange={setWidth} />
          <Plot label="Training loss over steps" x={[0, steps[steps.length - 1] ?? 1]} y={[0, top]} xLabel="training step" yLabel="loss"
            series={[{ name: "median and middle half", color: "var(--amber)",
              points: steps.map((s, i): [number, number] => [s, cell.loss_curve.median[i]!]),
              band: steps.map((s, i): [number, number, number] => [s, cell.loss_curve.q25[i]!, cell.loss_curve.q75[i]!]) }]} />
        </section>
      </div>
      <Table title="By width, from a random start" cells={cells} />
      <Table title="Starting near the exact solution" cells={data.compiled_init} />
      <Table title="Planted solution inside a wider network" cells={data.planted_init} />
    </>
  );
}

function Table({ title, cells }: { title: string; cells: LearnabilityCell[] }) {
  if (!cells.length) return null;
  return (
    <section className="panel spaced">
      <h2>{title}</h2>
      <div className="table-scroll">
        <table>
          <thead>
            <tr><th>Start</th><th>Units</th><th>Noise σ</th><th>Parameters</th><th>Success</th><th>95% interval</th><th>Median steps to success</th></tr>
          </thead>
          <tbody>
            {cells.map((c) => (
              <tr key={`${c.init}-${c.width}-${c.sigma}`}>
                <td>{INIT[c.init]}</td><td>{c.width}</td><td>{c.sigma ?? "–"}</td><td>{c.parameters}</td>
                <td>{c.n_success}/{c.n_seeds}</td><td>{pct(c.ci_low)} to {pct(c.ci_high)}</td>
                <td>{c.median_steps_to_success ?? "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
