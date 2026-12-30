import { useState } from "react";
import { useDatasets } from "../../data/load.ts";
import { evaluateRelu } from "../../engines/relu.ts";
import type { LifelikeRulesSchema } from "../../types/generated/lifelike_rules.ts";
import type { ReluExamples } from "../../types/generated/relu_examples.ts";
import { Fact, Loading, Select, Slider } from "../../ui/common.tsx";
import { Plot } from "../../ui/Plot.tsx";

export function ReluDemo() {
  const data = useDatasets<[ReluExamples, LifelikeRulesSchema]>("relu_examples", "lifelike_rules");
  return <Loading value={data}>{([relu, rules]) => <Demo relu={relu} rules={rules} />}</Loading>;
}

function Demo({ relu, rules }: { relu: ReluExamples; rules: LifelikeRulesSchema }) {
  const [id, setId] = useState("life");
  const [v, setV] = useState(2.5);
  const example = relu.examples.find((e) => e.id === id) ?? relu.examples[0]!;
  const { net } = example;
  const { units, out } = evaluateRelu(net, v);
  const points = Array.from({ length: 18 }, (_, k): [number, number] => [k / 2, evaluateRelu(net, k / 2).out]);
  const low = Math.min(0, ...points.map((p) => p[1]));
  const high = Math.max(1, ...points.map((p) => p[1]));
  const most = Math.max(...relu.histogram);
  const total = relu.histogram.reduce((a, b) => a + b, 0);

  return (
    <>
      <div className="row target-pick">
        <Select label="Rule" value={example.id}
          options={relu.examples.map((e) => [e.id, `${rules.find((r) => r.id === e.id)?.name ?? e.id} (${e.rulestring})`] as [string, string])}
          onChange={setId} />
      </div>
      <div className="cards">
        <section className="panel">
          <h2>The function</h2>
          <p className="note">
            v = live neighbours + {net.centre_weight} × the cell. Only the 18 dots are ever used: whole numbers are dead
            cells, halves are live ones.
          </p>
          <Plot label="Network output against v" x={[0, 8.5]} y={[low, high]} xTicks={[0, 1, 2, 3, 4, 5, 6, 7, 8]}
            yTicks={[0, 1]} xLabel="v" yLabel="next state"
            series={[{ name: "network output", color: "var(--mint)", points, dots: true }]}>
            {(sx, sy) => <circle cx={sx(v)} cy={sy(out)} r={8} fill="none" stroke="var(--amber)" strokeWidth={2.5} />}
          </Plot>
          <Slider label="Step through v" value={v} min={0} max={8.5} step={0.5} onChange={setV} />
          <dl className="facts">
            <Fact label="Cell">{v % 1 ? "alive" : "dead"}</Fact>
            <Fact label="Live neighbours">{Math.floor(v)}</Fact>
            <Fact label="Output">{out}</Fact>
          </dl>
        </section>
        <section className="panel">
          <h2>Inside: {net.biases.length} hidden units</h2>
          <p className="note">Each unit is ReLU(v + bias); the output adds them with these weights to {net.out_bias}.</p>
          <div className="table-scroll">
            <table>
              <thead><tr><th>Unit</th><th>Bias</th><th>Activation</th><th>Weight</th><th>Adds</th></tr></thead>
              <tbody>
                {units.map((a, i) => (
                  <tr key={i} className={a > 0 ? "" : "idle"}>
                    <td>{i + 1}</td><td className="mono">{net.biases[i]}</td><td className="mono">{a}</td>
                    <td className="mono">{net.out_weights[i]}</td><td className="mono">{a * net.out_weights[i]!}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
      <section className="panel spaced">
        <h2>How many units do rules need?</h2>
        <p className="note">
          Over all {total.toLocaleString("en-GB")} life-like rules: between 0 and {relu.histogram.length - 1}, with a mean
          of {relu.mean_hidden_units}. The highlighted bar is this rule.
        </p>
        <div className="histogram" role="img" aria-label="Histogram of hidden units over all rules">
          {relu.histogram.map((n, i) => (
            <div key={i} title={`${n.toLocaleString("en-GB")} rules need ${i} units`}>
              <span><i className={i === example.hidden_units ? "on" : ""} style={{ height: `${(100 * n) / most}%` }} /></span>
              <b>{i}</b>
            </div>
          ))}
        </div>
      </section>
    </>
  );
}
