import { useState } from "react";
import { useDatasets } from "../../data/load.ts";
import type { EcaAtlas } from "../../types/generated/eca_atlas.ts";
import type { ElementaryRulesSchema } from "../../types/generated/elementary_rules.ts";
import { Fact, Loading, Select } from "../../ui/common.tsx";

const COLORS = ["#f4bd6a", "#7cc4ff", "#b9a2ff", "#ff8a80", "#76e4c3"];

export function EcaMap() {
  const data = useDatasets<[EcaAtlas, ElementaryRulesSchema]>("eca_atlas", "elementary_rules");
  return <Loading value={data}>{([atlas, rules]) => <Map atlas={atlas} rules={rules} />}</Loading>;
}

function Map({ atlas, rules }: { atlas: EcaAtlas; rules: ElementaryRulesSchema }) {
  const [by, setBy] = useState<"cluster" | "class">("cluster");
  const [selected, setSelected] = useState(30);
  const W = 640;
  const H = 440;
  const xs = atlas.rows.map((r) => r.pca_x);
  const ys = atlas.rows.map((r) => r.pca_y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const sx = (v: number) => 18 + ((v - x0) / (x1 - x0)) * (W - 36);
  const sy = (v: number) => H - 18 - ((v - y0) / (y1 - y0)) * (H - 36);
  const color = (rule: number) => {
    if (by === "cluster") return COLORS[atlas.rows[rule]!.cluster]!;
    const c = rules[rule]!.wolfram_class;
    return c ? COLORS[c - 1]! : "#3a4154";
  };
  const row = atlas.rows[selected]!;
  const info = rules[selected]!;
  const chosen = atlas.clusterings.find((c) => c.k === atlas.chosen_k) ?? atlas.clusterings[0]!;
  const { contingency } = chosen;
  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const py = ((e.clientY - box.top) / box.height) * H;
    let best = -1;
    let distance = 30 * 30;
    for (const r of atlas.rows) {
      // Labelled reference rules win ties: many rules sit on the same point.
      const d = (sx(r.pca_x) - px) ** 2 + (sy(r.pca_y) - py) ** 2 - (rules[r.rule]!.wolfram_class ? 9 : 0);
      if (d < distance) [best, distance] = [r.rule, d];
    }
    if (best >= 0) setSelected(best);
  };

  return (
    <>
      <div className="workbench">
        <div className="stage">
          <Select label="Colour by" value={by}
            options={[["cluster", "Measured cluster"], ["class", "Wolfram class (labelled rules only)"]]} onChange={setBy} />
          <svg className="map" viewBox={`0 0 ${W} ${H}`} onPointerDown={pick} role="img"
            aria-label={`256 elementary rules by behaviour. Selected rule ${selected}.`}>
            {atlas.rows.map((r) => <circle key={r.rule} cx={sx(r.pca_x)} cy={sy(r.pca_y)} r={5} fill={color(r.rule)} opacity={0.75} />)}
            <circle cx={sx(row.pca_x)} cy={sy(row.pca_y)} r={11} fill="none" stroke="#fff" strokeWidth={2.5} />
          </svg>
          <p className="note">
            {(by === "cluster"
              ? chosen.summary.map((s) => [COLORS[s.cluster]!, `Cluster ${s.cluster + 1} (${s.size} rules)`] as const)
              : [1, 2, 3, 4].map((c) => [COLORS[c - 1]!, `Class ${["I", "II", "III", "IV"][c - 1]}`] as const)
            ).map(([c, label]) => (
              <span key={label} className="key"><i className="swatch" style={{ background: c }} />{label}</span>
            ))}
          </p>
        </div>
        <div className="panel">
          <label className="field">
            <span className="field-label">Rule number</span>
            <input type="number" min={0} max={255} value={selected}
              onChange={(e) => setSelected(Math.min(255, Math.max(0, Math.round(Number(e.target.value)) || 0)))} />
          </label>
          <dl className="facts">
            <Fact label="Cluster">{row.cluster + 1}</Fact>
            <Fact label="Wolfram class">{info.wolfram_class ?? "not labelled"}</Fact>
            <Fact label="Damage">{row.damage.toFixed(3)}</Fact>
            <Fact label="Compression">{row.compression.toFixed(3)}</Fact>
            <Fact label="Activity">{row.activity.toFixed(3)}</Fact>
            <Fact label="Block entropy">{row.block_entropy.toFixed(3)}</Fact>
          </dl>
          <p><a href={`#/eca?rule=${selected}`}>Run rule {selected} in the explorer</a></p>
        </div>
      </div>
      <div className="cards">
        <section className="panel">
          <h2>Clusters against Wolfram's classes</h2>
          <p className="note">How the {contingency.assignments.length} labelled rules fall into {chosen.k} clusters.</p>
          <div className="table-scroll">
            <table>
              <thead>
                <tr><th>Class</th>{contingency.clusters.map((c) => <th key={c}>Cluster {c + 1}</th>)}</tr>
              </thead>
              <tbody>
                {contingency.classes.map((cls, i) => (
                  <tr key={cls}>
                    <th>{["I", "II", "III", "IV"][cls - 1]}</th>
                    {contingency.counts[i]!.map((n, j) => <td key={j}>{n}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
        <section className="panel">
          <h2>Protocol</h2>
          <p className="note">
            {atlas.protocol.trials} trials per rule, width {atlas.protocol.width}, {atlas.protocol.steps} steps. The
            number of clusters was chosen by silhouette score ({chosen.silhouette.toFixed(3)} at k = {chosen.k}). The
            map shows the first two principal components of {atlas.embedding.features.join(", ").replace(/_/g, " ")}.
          </p>
        </section>
      </div>
    </>
  );
}
