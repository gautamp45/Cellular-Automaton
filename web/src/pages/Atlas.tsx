import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import type { PageProps } from "../App.tsx";
import { loadDataset, useDatasets, useLoad } from "../data/load.ts";
import { decodeCabin, type Table } from "../engines/cabin.ts";
import { formatRule, parseRule, ruleCode, ruleFromCode } from "../engines/lifelike.ts";
import type { BinaryTableHeader } from "../types/generated/binary_table_header.ts";
import type { LifelikeAtlasMeta } from "../types/generated/lifelike_atlas_meta.ts";
import type { LifelikeRulesSchema } from "../types/generated/lifelike_rules.ts";
import { Fact, Loading, PageHead, Select } from "../ui/common.tsx";
import type { Rgb } from "../ui/GridCanvas.tsx";
import { Plot } from "../ui/Plot.tsx";

export const CLUSTER_COLORS: Rgb[] = [[244, 189, 106], [124, 196, 255], [185, 162, 255], [255, 138, 128]];
export const rgb = (c: Rgb) => `rgb(${c.join(",")})`;

const VIEWS = {
  pca: { label: "Behaviour map (PCA)", x: "pca_x", y: "pca_y", xLabel: "principal component 1", yLabel: "principal component 2" },
  activity: { label: "λ vs activity", x: "lambda", y: "activity", xLabel: "Langton's λ", yLabel: "activity" },
  damage: { label: "λ vs damage spreading", x: "lambda", y: "damage", xLabel: "Langton's λ", yLabel: "damage" },
  density: { label: "λ vs final density", x: "lambda", y: "density", xLabel: "Langton's λ", yLabel: "final density" },
  compression: { label: "density vs compression", x: "density", y: "compression", xLabel: "final density", yLabel: "compression" },
} as const;
type View = keyof typeof VIEWS;

/** Plain-language name of a cluster from its centroid. */
function clusterName(c: Record<string, number>): string {
  if (c.activity! > 0.7) return "Flashing";
  if (c.activity! > 0.2) return "Noise-like";
  return c.density! < 0.3 ? "Dies into sparse ash" : "Freezes dense";
}

interface Data {
  table: Table;
  meta: LifelikeAtlasMeta;
}

async function loadAtlas(): Promise<Data> {
  const [header, bin, meta] = await Promise.all([
    loadDataset<BinaryTableHeader>("lifelike_atlas_header"),
    loadDataset<ArrayBuffer>("lifelike_atlas_bin", "binary"),
    loadDataset<LifelikeAtlasMeta>("lifelike_atlas_meta"),
  ]);
  if (!header || !bin || !meta) throw new Error("The rule-space atlas has not been exported.");
  return { table: decodeCabin(header, bin), meta };
}

export function AtlasPage({ query }: PageProps) {
  const atlas = useLoad(loadAtlas, "atlas");
  const rules = useDatasets<[LifelikeRulesSchema]>("lifelike_rules");
  return (
    <>
      <PageHead kicker="Rule space" title="Atlas of 131,072 rules">
        Every life-like rule without birth on zero neighbours, run once from the same random start and placed by how it
        behaved. Each dot is a rule; tap one to inspect it.
      </PageHead>
      <Loading value={atlas}>
        {(data) => <Loading value={rules}>{([named]) => <Atlas {...data} named={named} initialRule={query.get("rule")} />}</Loading>}
      </Loading>
    </>
  );
}

function rowOf(text: string | null): number | null {
  try {
    const code = ruleCode(parseRule(text ?? ""));
    return code % 2 === 0 ? code >> 1 : null;
  } catch {
    return null;
  }
}

function Atlas({ table, meta, named, initialRule }: Data & { named: LifelikeRulesSchema; initialRule: string | null }) {
  const [view, setView] = useState<View>("pca");
  const [hidden, setHidden] = useState<number[]>([]);
  const [selected, setSelected] = useState(() => rowOf(initialRule) ?? rowOf("B3/S23")!);
  const [search, setSearch] = useState("");
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 700, h: 525 });
  const { x: xName, y: yName, xLabel, yLabel } = VIEWS[view];
  const xs = table.columns[xName]!;
  const ys = table.columns[yName]!;
  const cluster = table.columns.cluster!;

  const bounds = useMemo(() => {
    const range = (a: ArrayLike<number>) => {
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 0; i < a.length; i++) {
        if (a[i]! < lo) lo = a[i]!;
        if (a[i]! > hi) hi = a[i]!;
      }
      return [lo, hi] as const;
    };
    return { x: range(xs), y: range(ys) };
  }, [xs, ys]);

  const PAD = 10;
  const px = (v: number) => PAD + ((v - bounds.x[0]) / (bounds.x[1] - bounds.x[0])) * (size.w - 2 * PAD);
  const py = (v: number) => size.h - PAD - ((v - bounds.y[0]) / (bounds.y[1] - bounds.y[0])) * (size.h - 2 * PAD);

  useEffect(() => {
    const el = canvas.current!;
    const observer = new ResizeObserver(() => {
      const w = Math.round(el.clientWidth);
      if (w) setSize({ w, h: Math.round(Math.min(w * 0.85, 560)) });
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const context = canvas.current!.getContext("2d")!;
    const image = context.createImageData(size.w, size.h);
    const d = image.data;
    for (let i = 0; i < d.length; i += 4) d.set([13, 16, 23, 255], i);
    // Draw tiny clusters more opaque so they stay visible.
    const small = new Set(meta.clusters.filter((c) => c.size < 1000).map((c) => c.cluster));
    for (let row = 0; row < table.rows; row++) {
      const k = cluster[row]!;
      if (hidden.includes(k)) continue;
      const color = CLUSTER_COLORS[k % CLUSTER_COLORS.length]!;
      const alpha = small.has(k) ? 0.8 : 0.35;
      const x = Math.round(px(xs[row]!));
      const y = Math.round(py(ys[row]!));
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const o = 4 * ((y + dy) * size.w + x + dx);
          for (let c = 0; c < 3; c++) d[o + c] = d[o + c]! + (color[c]! - d[o + c]!) * alpha;
        }
      }
    }
    context.putImageData(image, 0, 0);
  }, [table, view, hidden, size]);

  const pick = (e: PointerEvent<HTMLCanvasElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const tx = ((e.clientX - box.left) / box.width) * size.w;
    const ty = ((e.clientY - box.top) / box.height) * size.h;
    let best = -1;
    let distance = 15 * 15;
    for (let row = 0; row < table.rows; row++) {
      if (hidden.includes(cluster[row]!)) continue;
      // Named rules win near-ties so that they can be hit among thousands of neighbours.
      const bonus = table.columns.is_catalog![row] ? 16 : 0;
      const d = (px(xs[row]!) - tx) ** 2 + (py(ys[row]!) - ty) ** 2 - bonus;
      if (d < distance) {
        distance = d;
        best = row;
      }
    }
    if (best >= 0) setSelected(best);
  };

  const code = selected * 2;
  const rulestring = formatRule(ruleFromCode(code));
  const known = named.find((r) => r.code === code);
  const info = meta.clusters.find((c) => c.cluster === cluster[selected])!;
  const column = (name: string) => table.columns[name]![selected]!;
  const searched = rowOf(search);
  const bins = meta.edge_of_chaos;
  const mid = (i: number) => (bins[i]!.lambda_lo + bins[i]!.lambda_hi) / 2;
  const curve = (name: "activity" | "damage" | "compression") => bins.map((b, i): [number, number] => [mid(i), b[`${name}_median`]]);

  return (
    <>
      <div className="workbench">
        <div className="stage">
          <Select label="View" value={view} options={Object.entries(VIEWS).map(([k, v]) => [k as View, v.label] as [View, string])} onChange={setView} />
          <div className="scatter">
            <canvas ref={canvas} width={size.w} height={size.h} style={{ height: size.h }} onPointerDown={pick} role="img"
              aria-label={`Scatter plot of all rules, ${yLabel} against ${xLabel}. Selected: ${rulestring}`} />
            <svg viewBox={`0 0 ${size.w} ${size.h}`} aria-hidden="true">
              <circle cx={px(xs[selected]!)} cy={py(ys[selected]!)} r={9} fill="none" stroke="#fff" strokeWidth={2} />
              <circle cx={px(xs[selected]!)} cy={py(ys[selected]!)} r={2.5} fill="#fff" />
              <text x={size.w - PAD} y={size.h - PAD} textAnchor="end">{xLabel} →</text>
              <text x={PAD} y={PAD + 8}>↑ {yLabel}</text>
            </svg>
          </div>
          <div className="row" role="group" aria-label="Show clusters">
            {meta.clusters.map((c) => (
              <button key={c.cluster} aria-pressed={!hidden.includes(c.cluster)}
                onClick={() => setHidden(hidden.includes(c.cluster) ? hidden.filter((k) => k !== c.cluster) : [...hidden, c.cluster])}>
                <i className="swatch" style={{ background: rgb(CLUSTER_COLORS[c.cluster]!) }} />
                {clusterName(c.centroid)} ({c.size.toLocaleString("en-GB")})
              </button>
            ))}
          </div>
        </div>

        <div className="panel">
          <h2>{known?.name ?? rulestring}</h2>
          <dl className="facts">
            <Fact label="Rulestring">{rulestring}</Fact>
            <Fact label="Cluster">{clusterName(info.centroid)}</Fact>
            <Fact label="Final density">{column("density").toFixed(3)}</Fact>
            <Fact label="Activity">{column("activity").toFixed(3)}</Fact>
            <Fact label="Damage spreading">{column("damage").toFixed(3)}</Fact>
            <Fact label="Compression">{column("compression").toFixed(3)}</Fact>
            <Fact label="Langton's λ">{column("lambda").toFixed(3)}</Fact>
            <Fact label="Mean-field ρ">{column("mf_rho").toFixed(3)}</Fact>
          </dl>
          <p><a href={`#/life?rule=${encodeURIComponent(rulestring)}`}>Run {rulestring} in the playground</a></p>
          <Select label="Jump to a named rule" value={known && code % 2 === 0 ? String(selected) : ""}
            options={[["", "Choose…"], ...named.filter((r) => r.code % 2 === 0).map((r) => [String(r.code >> 1), r.name] as [string, string])]}
            onChange={(v) => v && setSelected(Number(v))} />
          <label className="field">
            <span className="field-label">Or type any rulestring</span>
            <input type="text" placeholder="B36/S23" value={search} spellCheck={false}
              onChange={(e) => {
                setSearch(e.target.value);
                const row = rowOf(e.target.value);
                if (row !== null) setSelected(row);
              }} />
          </label>
          {search && searched === null ? <p className="note">Not in the atlas: use B…/S… without B0.</p> : null}
        </div>
      </div>

      <div className="cards">
        <section className="panel">
          <h2>Is there an edge of chaos?</h2>
          <p className="note">
            Rules binned by λ into {bins.length} groups of roughly equal size; each line is the median of its group. One run
            per rule, from one start.
          </p>
          <Plot label="Median activity, damage and compression against lambda" x={[0, 1]} y={[0, 1.2]} xLabel="Langton's λ" yLabel="median"
            yTicks={[0, 0.3, 0.6, 0.9, 1.2]}
            series={[
              { name: "activity", color: "var(--mint)", points: curve("activity"), dots: true },
              { name: "damage", color: "var(--coral)", points: curve("damage"), dots: true },
              { name: "compression", color: "var(--sky)", points: curve("compression"), dots: true },
            ]} />
          <dl className="facts">
            {meta.correlations.map((c) => (
              <Fact key={c.feature} label={`Spearman: λ vs ${c.feature.replace("_", " ")}`}>{c.spearman_with_lambda.toFixed(3)}</Fact>
            ))}
          </dl>
        </section>
        <section className="panel">
          <h2>How the map was made</h2>
          <p className="note">
            {meta.protocol.n_rows.toLocaleString("en-GB")} rules on a {meta.protocol.grid} × {meta.protocol.grid} torus for{" "}
            {meta.protocol.steps} steps. Features: {meta.embedding_features.join(", ").replace(/_/g, " ")}. The first two
            principal components explain {(100 * meta.explained_variance.reduce((a, b) => a + b, 0)).toFixed(1)}% of the
            variance, and k-means found {meta.chosen_k} groups.
          </p>
        </section>
      </div>
    </>
  );
}
