import { useMemo, useRef, useState } from "react";
import type { PageProps } from "../App.tsx";
import { paramsOf } from "../data/engines.ts";
import { assetUrl, loadDataset, useDatasets, useLoad } from "../data/load.ts";
import { Explainer } from "../data/markdown.tsx";
import { hiddenActivations, loadNca, ncaDamage, ncaSeed, ncaStep, ncaToRgba, type NcaNet } from "../engines/nca.ts";
import { mulberry32 } from "../engines/rng.ts";
import type { EnginesSchema } from "../types/generated/engines.ts";
import type { NcaEvaluation } from "../types/generated/nca_evaluation.ts";
import type { NcaModel, NcaModelsSchema } from "../types/generated/nca_models.ts";
import type { NcaWeights } from "../types/generated/nca_weights.ts";
import { Fact, Loading, PageHead, Select, Slider, useTicker } from "../ui/common.tsx";
import { GridCanvas } from "../ui/GridCanvas.tsx";

type Data = [EnginesSchema, NcaModelsSchema];

export function NcaPage({ query }: PageProps) {
  const data = useDatasets<Data>("engines", "nca_models");
  return (
    <>
      <PageHead kicker="Neural cellular automata" title="Grow it, then damage it">
        Every cell runs the same small neural network, seeing only its neighbours. A single seed cell grows into an
        image. Tap the picture to erase part of it and watch what happens.
      </PageHead>
      <Loading value={data}>{(d) => <Lab data={d} initialModel={query.get("model")} />}</Loading>
      <Explainer slug="nca" />
    </>
  );
}

const title = (s: string) => (/^l\d$/.test(s) ? s.toUpperCase() : s[0]!.toUpperCase() + s.slice(1));
const variant = (m: NcaModel) =>
  `${title(m.filter)} filter, ${title(m.loss)} loss${m.trained_with_damage ? ", trained with damage" : ""}`;

function Lab({ data: [engines, models], initialModel }: { data: Data; initialModel: string | null }) {
  const p = paramsOf(engines, "nca");
  const [id, setId] = useState(
    () => models.find((m) => m.id === initialModel)?.id ?? (p.model!.default as string),
  );
  const model = models.find((m) => m.id === id)!;
  const net = useLoad(async () => {
    const weights = await loadDataset<NcaWeights>(`nca_weights/${id}`);
    if (!weights) throw new Error(`No weights exported for ${id}`);
    return loadNca(weights);
  }, id);
  const targets = [...new Set(models.map((m) => m.target))];
  const pick = (target: string) =>
    setId((models.find((m) => m.target === target && m.filter === model.filter && m.loss === model.loss) ??
      models.find((m) => m.target === target))!.id);

  return (
    <>
      <div className="row nca-pick">
        <Select label="Target image" value={model.target} options={targets} onChange={pick} />
        <Select label="Trained model" value={id}
          options={models.filter((m) => m.target === model.target).map((m) => [m.id, variant(m)] as [string, string])}
          onChange={setId} />
      </div>
      <Loading value={net}>{(n) => <Grower key={n.id} net={n} model={model} params={p} />}</Loading>
    </>
  );
}

type ViewMode = "colour" | "alpha" | "channel" | "unit";

function Grower({ net, model, params: p }: { net: NcaNet; model: NcaModel; params: ReturnType<typeof paramsOf> }) {
  const size = net.gridSize + 2 * net.padding;
  const [world, setWorld] = useState(() => ({ x: ncaSeed(net, size), step: 0 }));
  const [fireRate, setFireRate] = useState(net.fireRate);
  const [radius, setRadius] = useState(p.damage_radius!.default as number);
  const [seed, setSeed] = useState(p.seed!.default as number);
  const [fps, setFps] = useState(20);
  const [running, setRunning] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [mode, setMode] = useState<ViewMode>("colour");
  const [index, setIndex] = useState(4);
  const random = useRef(mulberry32(seed));
  const target = useLoad(() => assetUrl(model.target_path), model.target_path);

  const step = () =>
    setWorld((w) => ({ x: ncaStep(net, w.x, size, size, fireRate, random.current), step: w.step + 1 }));
  useTicker(running, fps, step);

  const restart = (nextSeed: number) => {
    setSeed(nextSeed);
    random.current = mulberry32(nextSeed);
    setWorld({ x: ncaSeed(net, size), step: 0 });
  };
  const damage = (cx: number, cy: number) =>
    setWorld((w) => ({ ...w, x: ncaDamage(w.x, net.channels, size, cx, cy, radius) }));
  const toUnit = (i: number) => -1 + (2 * i) / (size - 1);

  const activations = useMemo(
    () => (mode === "unit" ? hiddenActivations(net, world.x, size, size) : null),
    [mode, net, world.x, size],
  );
  /** The unit with the largest total activation right now, so the view does not open on a silent one. */
  const busiestUnit = () => {
    const all = hiddenActivations(net, world.x, size, size);
    let best = 0;
    let most = -1;
    for (let u = 0; u < net.hidden; u++) {
      let total = 0;
      for (let i = 0; i < size * size; i++) total += all[u * size * size + i]!;
      if (total > most) [best, most] = [u, total];
    }
    return best;
  };
  const unit = Math.min(index, net.hidden - 1);
  const channel = Math.min(Math.max(index, 4), net.channels - 1);

  const draw = (rgba: Uint8ClampedArray) => {
    if (mode === "colour") return ncaToRgba(world.x, size, rgba);
    const n = size * size;
    const values =
      mode === "unit" ? activations!.subarray(unit * n, (unit + 1) * n)
      : world.x.subarray((mode === "alpha" ? 3 : channel) * n, ((mode === "alpha" ? 3 : channel) + 1) * n);
    let peak = 0;
    for (const v of values) peak = Math.max(peak, Math.abs(v));
    values.forEach((v, i) => {
      // Diverging: mint for positive, coral for negative, scaled to the largest magnitude.
      const t = peak ? Math.abs(v) / peak : 0;
      const to = v >= 0 ? [118, 228, 195] : [255, 138, 128];
      for (let c = 0; c < 3; c++) rgba[4 * i + c] = 13 + (to[c]! - 13) * t;
      rgba[4 * i + 3] = 255;
    });
  };

  return (
    <>
      <div className="workbench">
        <div className="stage">
          <div className="nca-stage">
            <GridCanvas width={size} height={size} draw={draw} label="Neural CA state. Tap to erase a disc."
              onCell={(x, y) => damage(toUnit(x), toUnit(y))} />
          </div>
          <div className="row">
            <button className="primary" onClick={() => setRunning(!running)}>{running ? "Pause" : "Run"}</button>
            <button onClick={step} disabled={running}>Step</button>
            <button onClick={() => restart(seed)}>Regrow from seed</button>
            <button onClick={() => damage(random.current() - 0.5, random.current() - 0.5)}>Random damage</button>
            <span className="note mono" role="status">update {world.step}</span>
          </div>
        </div>
        <div className="panel">
          <div className="row target">
            {target.state === "ready" ? <img src={target.data} alt={`Target image: ${model.target}`} width={84} height={84} /> : null}
            <p className="note">The 28 × 28 target this model was trained to grow.</p>
          </div>
          <Slider label="Fire rate (chance a cell updates)" value={fireRate} min={p.fire_rate!.min!} max={p.fire_rate!.max!} step={p.fire_rate!.step!} onChange={setFireRate} />
          <Slider label="Damage radius" value={radius} min={p.damage_radius!.min!} max={p.damage_radius!.max!} step={p.damage_radius!.step!} onChange={setRadius} />
          <Slider label="Speed" value={fps} min={1} max={60} format={(v) => `${v} updates/s`} onChange={setFps} />
          <Select label="Show" value={mode}
            options={[["colour", "The image"], ["alpha", "Aliveness (alpha)"], ["channel", "A hidden state channel"], ["unit", "A hidden unit of the network"]]}
            onChange={(m) => { setMode(m); setIndex(m === "channel" ? 4 : m === "unit" ? busiestUnit() : 0); }} />
          {mode === "channel" ? <Slider label="Channel" value={channel} min={4} max={net.channels - 1} onChange={setIndex} /> : null}
          {mode === "unit" ? <Slider label="Hidden unit" value={unit} min={0} max={net.hidden - 1} onChange={setIndex} /> : null}
          <button onClick={() => restart(seed + 1)}>Regrow with a new firing pattern</button>
        </div>
      </div>
      <Measured model={model} />
    </>
  );
}

const sci = (v: number) => v.toExponential(1);

function Measured({ model }: { model: NcaModel }) {
  const evaluation = useLoad(() => loadDataset<NcaEvaluation>("nca_evaluation"), "nca_evaluation");
  const gif = useLoad(
    async () => (model.animation_path ? assetUrl(model.animation_path) : null),
    model.animation_path ?? "none",
  );
  const data = evaluation.state === "ready" ? evaluation.data : null;
  const result = data?.models.find((m) => m.id === model.id);
  return (
    <div className="cards">
      {result && data ? (
        <section className="panel">
          <h2>How this model did</h2>
          <dl className="facts">
            <Fact label="Error after 200 updates">{sci(result.mse_200.mean)}</Fact>
            <Fact label="Error after 1000 updates">{sci(result.mse_1000.mean)}</Fact>
            <Fact label="Converged">{result.converged ? "yes" : "no"}</Fact>
            <Fact label="Updates to repair damage">
              {result.regen_steps
                ? `${result.regen_steps.mean.toFixed(1)} [${result.regen_steps.ci_low.toFixed(1)}, ${result.regen_steps.ci_high.toFixed(1)}]`
                : "not measured"}
            </Fact>
            <Fact label="Runs that recovered">{result.regen_defined ? `${result.regen_recovered} of ${result.regen_defined}` : "not measured"}</Fact>
          </dl>
          <p className="note">{data.caveat}</p>
          <p><a href="#/studies?tab=nca">Compare all filters and losses</a></p>
        </section>
      ) : null}
      {gif.state === "ready" && gif.data ? (
        <section className="panel">
          <h2>Reference growth animation</h2>
          <p className="note">Rendered by the Python reference implementation.</p>
          <img className="gif" src={gif.data} alt={`Growth animation of ${model.id}`} loading="lazy" />
        </section>
      ) : null}
    </div>
  );
}
