import { useState } from "react";
import { useDatasets } from "../../data/load.ts";
import { Explainer } from "../../data/markdown.tsx";
import type { InferenceStudy } from "../../types/generated/inference_study.ts";
import { Loading, Select } from "../../ui/common.tsx";
import { Plot } from "../../ui/Plot.tsx";

export function InferenceStudyView() {
  const data = useDatasets<[InferenceStudy]>("inference_study");
  return <Loading value={data}>{([study]) => <Study study={study} />}</Loading>;
}

const pct = (v: number) => `${(100 * v).toFixed(1)}%`;

function Study({ study }: { study: InferenceStudy }) {
  const { protocol, cells } = study;
  const [eps, setEps] = useState(String(protocol.eps_values[0]));
  const at = cells.filter((c) => c.eps === Number(eps)).sort((a, b) => a.k - b.k);
  const x: [number, number] = [Math.min(...protocol.ks), Math.max(...protocol.ks)];
  return (
    <>
      <div className="row target-pick">
        <Select label="Output noise ε" value={eps} options={protocol.eps_values.map((v) => String(v))} onChange={setEps} />
      </div>
      <div className="cards">
        <section className="panel">
          <h2>Success against rollout length</h2>
          <p className="note">
            {protocol.n_rules} rules, {protocol.grid} × {protocol.grid} grids, {protocol.restarts} random restarts each.
            The exhaustive search is exact at every length.
          </p>
          <Plot label="Success rate against number of steps k" x={x} y={[0, 1]} xTicks={protocol.ks} xLabel="rollout length k"
            yLabel="success rate" format={(v) => `${Math.round(100 * v)}%`}
            series={[
              { name: "one restart (95% interval)", color: "var(--coral)", dots: true,
                points: at.map((c): [number, number] => [c.k, c.success_rate]),
                band: at.map((c): [number, number, number] => [c.k, c.success_ci_low, c.success_ci_high]) },
              { name: `best of ${protocol.restarts}`, color: "var(--mint)", dots: true,
                points: at.map((c): [number, number] => [c.k, c.best_of_restarts_rate]),
                band: at.map((c): [number, number, number] => [c.k, c.best_ci_low, c.best_ci_high]) },
            ]} />
        </section>
        <section className="panel">
          <h2>Wall-clock time</h2>
          <p className="note">Mean seconds per instance on the machine that ran the study.</p>
          <Plot label="Seconds per instance against k" x={x} y={[0, Math.ceil(Math.max(...cells.map((c) => c.exhaustive_seconds_mean)))]}
            xTicks={protocol.ks} xLabel="rollout length k" yLabel="seconds" format={(v) => v.toFixed(0)}
            series={[
              { name: "gradient descent", color: "var(--coral)", dots: true, points: at.map((c): [number, number] => [c.k, c.fit_seconds_mean]) },
              { name: "exhaustive search", color: "var(--sky)", dots: true, points: at.map((c): [number, number] => [c.k, c.exhaustive_seconds_mean]) },
            ]} />
        </section>
      </div>
      <section className="panel spaced">
        <h2>The numbers at ε = {eps}</h2>
        <div className="table-scroll">
          <table>
            <thead>
              <tr><th>k</th><th>Success</th><th>95% interval</th><th>Best of {protocol.restarts}</th><th>Bit errors</th><th>Identifiable bits</th></tr>
            </thead>
            <tbody>
              {at.map((c) => (
                <tr key={c.k}>
                  <td>{c.k}</td><td>{pct(c.success_rate)}</td><td>{pct(c.success_ci_low)} to {pct(c.success_ci_high)}</td>
                  <td>{pct(c.best_of_restarts_rate)}</td><td>{pct(c.bit_error_rate)}</td><td>{c.identifiable_bits_mean.toFixed(1)} of 18</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <Explainer slug="inference" />
    </>
  );
}
