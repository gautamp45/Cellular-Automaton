import { useState } from "react";
import { useDatasets } from "../../data/load.ts";
import type { NcaEvaluation, Interval } from "../../types/generated/nca_evaluation.ts";
import type { NcaModel, NcaModelsSchema } from "../../types/generated/nca_models.ts";
import { Loading, Select } from "../../ui/common.tsx";
import { Plot } from "../../ui/Plot.tsx";

export function NcaStudy() {
  const data = useDatasets<[NcaEvaluation, NcaModelsSchema]>("nca_evaluation", "nca_models");
  return <Loading value={data}>{([e, m]) => <Ablation evaluation={e} models={m} />}</Loading>;
}

const COLORS = ["#76e4c3", "#f4bd6a", "#7cc4ff", "#ff8a80", "#b9a2ff", "#e6e9f2", "#a3d977", "#ff9ed2", "#9aa3b8"];
const sci = (v: number) => v.toExponential(1);
const interval = (i: Interval | null, f: (v: number) => string) => (i ? `${f(i.mean)} [${f(i.ci_low)}, ${f(i.ci_high)}]` : "–");
const title = (s: string) => (/^l\d$/.test(s) ? s.toUpperCase() : s[0]!.toUpperCase() + s.slice(1));
const label = (m: NcaModel) => `${title(m.filter)}, ${title(m.loss)}${m.trained_with_damage ? ", damage-trained" : ""}`;

function Ablation({ evaluation, models }: { evaluation: NcaEvaluation; models: NcaModelsSchema }) {
  const targets = [...new Set(models.map((m) => m.target))];
  const [target, setTarget] = useState(targets.includes("chest") ? "chest" : targets[0]!);
  const rows = models
    .filter((m) => m.target === target)
    .map((m) => ({ model: m, result: evaluation.models.find((r) => r.id === m.id)! }))
    .sort((a, b) => a.result.mse_200.mean - b.result.mse_200.mean);
  const [picked, setPicked] = useState<string[]>(["chest-l2-sobel", "chest-l2-sobel-damage", "chest-l2-gaussian"]);
  const shown = rows.filter((r) => picked.includes(r.model.id));
  const series = (shown.length ? shown : rows.slice(0, 2)).map((r, i) => ({
    name: label(r.model),
    color: COLORS[i % COLORS.length]!,
    points: r.result.curve.steps.map((s, k): [number, number] => [s, r.result.curve.mean[k]!]),
    band: r.result.curve.steps.map((s, k): [number, number, number] => [s, r.result.curve.ci_low[k]!, r.result.curve.ci_high[k]!]),
  }));
  const { protocol } = evaluation;
  const worst = Math.log10(1e-1);
  const best = Math.log10(1e-4);
  const comparisons = evaluation.comparisons.filter((c) => c.target === target);

  return (
    <>
      <p className="note caveat"><strong>Read this first.</strong> {evaluation.caveat}</p>
      <div className="row target-pick">
        <Select label="Target image" value={target} options={targets} onChange={(t) => {
          setTarget(t);
          setPicked([`${t}-l2-sobel`, `${t}-l2-gaussian`]);
        }} />
      </div>
      <section className="panel">
        <h2>Error after 200 updates</h2>
        <p className="note">
          Mean squared error against the target over {protocol.seeds} seeds, with 95% intervals. Bars use a log scale;
          shorter is better. Tick a model to plot its curve.
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Model</th><th>Error after 200</th><th aria-hidden="true">log scale</th><th>Error after 1000</th>
                <th>Updates to repair</th><th>Recovered</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ model, result }) => (
                <tr key={model.id}>
                  <td>
                    <label className="check">
                      <input type="checkbox" checked={picked.includes(model.id)}
                        onChange={() => setPicked(picked.includes(model.id) ? picked.filter((p) => p !== model.id) : [...picked, model.id])} />
                      <a href={`#/nca?model=${model.id}`}>{label(model)}</a>
                    </label>
                  </td>
                  <td className="mono">{interval(result.mse_200, sci)}</td>
                  <td aria-hidden="true">
                    <span className="logbar">
                      <i style={{ width: `${Math.max(2, Math.min(100, (100 * (Math.log10(result.mse_200.mean) - best)) / (worst - best)))}%` }} />
                    </span>
                  </td>
                  <td className="mono">{sci(result.mse_1000.mean)}</td>
                  <td className="mono">{interval(result.regen_steps, (v) => v.toFixed(1))}</td>
                  <td className="mono">{result.regen_defined ? `${result.regen_recovered}/${result.regen_defined}` : "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <div className="cards">
        <section className="panel">
          <h2>Error over time</h2>
          <p className="note">A disc of cells is erased after update {protocol.damage_at}.</p>
          <Plot label="Mean squared error over updates" x={[0, protocol.steps]} y={[1e-4, 1]} yLog yTicks={[1e-4, 1e-3, 1e-2, 1e-1, 1]}
            xLabel="update" yLabel="error (log)" series={series} />
        </section>
        <section className="panel">
          <h2>Other fire rates</h2>
          <p className="note">
            Error after 200 updates when cells fire more or less often than in training ({protocol.fire_rate}), for models
            that converged.
          </p>
          <Plot label="Error against fire rate" x={[0, 1]} y={[1e-4, 1e-1]} yLog yTicks={[1e-4, 1e-3, 1e-2, 1e-1]}
            xTicks={protocol.robustness_rates} xLabel="fire rate" yLabel="error (log)"
            series={(shown.length ? shown : rows.slice(0, 2)).flatMap((r, i) =>
              r.result.robustness
                ? [{ name: label(r.model), color: COLORS[i % COLORS.length]!, dots: true,
                    points: r.result.robustness.map((p): [number, number] => [p.fire_rate, p.mse_200.mean]) }]
                : [])} />
        </section>
      </div>
      <details className="panel comparisons">
        <summary>Paired comparisons for {target} ({comparisons.length})</summary>
        <p className="note">Differences between two models run with the same seeds; p-values are Holm-adjusted permutation tests.</p>
        <div className="table-scroll">
          <table>
            <thead><tr><th>A</th><th>B</th><th>Metric</th><th>Mean difference</th><th>Holm p</th></tr></thead>
            <tbody>
              {comparisons.map((c) => (
                <tr key={`${c.a}-${c.b}-${c.metric}`}>
                  <td>{c.a}</td><td>{c.b}</td><td>{c.metric.replace(/_/g, " ")}</td>
                  <td className="mono">{c.mean_diff.toExponential(2)}</td><td className="mono">{c.p_holm.toExponential(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </>
  );
}
