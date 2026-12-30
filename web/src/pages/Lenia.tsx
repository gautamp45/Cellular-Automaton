import { useMemo, useState } from "react";
import { paramsOf } from "../data/engines.ts";
import { useDatasets } from "../data/load.ts";
import { Explainer } from "../data/markdown.tsx";
import { leniaKernel, leniaStep, parseLeniaCells, type LeniaParams } from "../engines/lenia.ts";
import { randomBits, mulberry32 } from "../engines/rng.ts";
import type { EnginesSchema } from "../types/generated/engines.ts";
import type { LeniaPreset, LeniaPresetsSchema } from "../types/generated/lenia_presets.ts";
import { Fact, Loading, PageHead, Select, Slider, useTicker } from "../ui/common.tsx";
import { GridCanvas, type Rgb } from "../ui/GridCanvas.tsx";
import { Plot } from "../ui/Plot.tsx";

type Data = [EnginesSchema, LeniaPresetsSchema];

export function LeniaPage() {
  const data = useDatasets<Data>("engines", "lenia_presets");
  return (
    <>
      <PageHead kicker="Continuous automata" title="Lenia">
        Cells hold any value from 0 to 1, neighbourhoods are smooth rings, and time moves in small steps. With the right
        numbers, shapes hold themselves together and travel.
      </PageHead>
      <Loading value={data}>{(d) => <Dish data={d} />}</Loading>
      <Explainer slug="lenia" />
    </>
  );
}

const STOPS: Rgb[] = [[13, 16, 23], [52, 36, 105], [135, 54, 130], [224, 92, 96], [250, 176, 96], [252, 246, 190]];
function heat(v: number): Rgb {
  const t = Math.min(1, Math.max(0, v)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(t));
  return STOPS[i]!.map((c, k) => c + (STOPS[i + 1]![k]! - c) * (t - i)) as Rgb;
}
const paintHeat = (values: ArrayLike<number>) => (rgba: Uint8ClampedArray) => {
  for (let i = 0; i < values.length; i++) rgba.set([...heat(values[i]!), 255], 4 * i);
};

/** Put the preset's creature (if it has one) centred at (cx, cy) on a torus. */
function stamp(field: Float32Array, size: number, preset: LeniaPreset, cx: number, cy: number): Float32Array {
  const out = field.slice();
  const { h, w, data } = parseLeniaCells(preset.cells_rle!);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const ty = (((cy - Math.floor(h / 2) + y) % size) + size) % size;
      const tx = (((cx - Math.floor(w / 2) + x) % size) + size) % size;
      out[ty * size + tx] = data[y * w + x]!;
    }
  }
  return out;
}

function initialField(preset: LeniaPreset, size: number, seed: number): Float32Array {
  if (preset.cells_rle) return stamp(new Float32Array(size * size), size, preset, size >> 1, size >> 1);
  return Float32Array.from(randomBits(size * size, 0.3, seed));
}

function Dish({ data: [engines, presets] }: { data: Data }) {
  const p = paramsOf(engines, "lenia");
  const [presetId, setPresetId] = useState(p.preset!.default as string);
  const preset = presets.find((x) => x.id === presetId)!;
  const [size, setSize] = useState(128);
  const [params, setParams] = useState<LeniaParams>(preset);
  const [seed, setSeed] = useState(0);
  const [fps, setFps] = useState(20);
  const [running, setRunning] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [world, setWorld] = useState(() => ({ field: initialField(preset, size, 0), step: 0 }));

  const life = params.kernel_core === "life_box";
  const kernel = useMemo(() => leniaKernel(params), [params]);
  const step = () =>
    setWorld((w) => ({ field: leniaStep(w.field, size, size, kernel, params), step: w.step + 1 }));
  useTicker(running, fps, step);

  const load = (id: string, nextSize = size, nextSeed = seed) => {
    const next = presets.find((x) => x.id === id)!;
    setPresetId(id);
    setParams(next);
    setSize(nextSize);
    setSeed(nextSeed);
    setWorld({ field: initialField(next, nextSize, nextSeed), step: 0 });
  };
  const click = (x: number, y: number, start: boolean) => {
    if (!start) return;
    setWorld((w) => ({
      ...w,
      field: preset.cells_rle ? stamp(w.field, size, preset, x, y) : w.field.map((v, i) => (i === y * size + x ? 1 - v : v)),
    }));
  };
  const noise = () => {
    const random = mulberry32(seed + 1);
    setSeed(seed + 1);
    setWorld({ field: Float32Array.from({ length: size * size }, () => random()), step: 0 });
  };

  const set = (patch: Partial<LeniaParams>) => setParams({ ...params, ...patch });
  const slider = (name: "R" | "T" | "mu" | "sigma", digits: number) => {
    const spec = p[name]!;
    return (
      <Slider key={name} label={spec.label} value={params[name]!} min={spec.min!} max={spec.max!} step={spec.step!}
        format={(v) => v.toFixed(digits)} onChange={(v) => set({ [name]: v })} />
    );
  };

  // The kernel as a picture, scaled to its own maximum.
  const R = life ? 1 : params.R!;
  const kernelImage = useMemo(() => {
    const side = 2 * R + 1;
    const image = new Float32Array(side * side);
    const peak = Math.max(...kernel.weight);
    kernel.weight.forEach((v, i) => (image[(kernel.dy[i]! + R) * side + kernel.dx[i]! + R] = v / peak));
    return { side, image };
  }, [kernel, R]);
  const growth = Array.from({ length: 201 }, (_, i): [number, number] => {
    const u = i / 400;
    return [u, 2 * Math.exp(-((u - params.mu!) ** 2) / (2 * params.sigma! ** 2)) - 1];
  });
  const mass = world.field.reduce((a, b) => a + b, 0);

  return (
    <>
      <div className="workbench">
        <div className="stage">
          <GridCanvas width={size} height={size} draw={paintHeat(world.field)} onCell={click}
            label={preset.cells_rle ? "Lenia field. Tap to place another creature." : "Lenia field. Tap to flip a cell."} />
          <div className="row">
            <button className="primary" onClick={() => setRunning(!running)}>{running ? "Pause" : "Run"}</button>
            <button onClick={step} disabled={running}>Step</button>
            <button onClick={() => load(presetId)}>Reset</button>
            <button onClick={noise}>Random field</button>
            <button onClick={() => setWorld({ field: new Float32Array(size * size), step: 0 })}>Clear</button>
            <span className="note mono" role="status">step {world.step} · mass {mass.toFixed(0)}</span>
          </div>
          <p className="note">{preset.cells_rle ? "Tap the field to add a creature." : "Tap the field to flip a cell."}</p>
        </div>
        <div className="panel">
          <Select label="Preset" value={presetId} options={presets.map((x) => [x.id, x.name] as [string, string])} onChange={(id) => load(id)} />
          {life ? (
            <p className="note">
              Conway's Life written as a Lenia: a 3 × 3 box kernel, one time step per update, and a step-shaped growth
              function. The result is exactly B3/S23.
            </p>
          ) : (
            <>
              {slider("R", 0)}
              {slider("T", 1)}
              {slider("mu", 3)}
              {slider("sigma", 4)}
              <button onClick={() => setParams(preset)}>Restore the preset's numbers</button>
              <p className="note">Creatures are fragile: small changes to μ or σ usually make them die or explode.</p>
            </>
          )}
          <Slider label="Speed" value={fps} min={1} max={60} format={(v) => `${v} steps/s`} onChange={setFps} />
          <Select label="Field" value={String(size)} options={[["64", "64 × 64"], ["128", "128 × 128"], ["256", "256 × 256"]]}
            onChange={(v) => load(presetId, Number(v))} />
          {preset.id !== "life_as_lenia" ? (
            <button onClick={() => load("life_as_lenia")}>Life is a Lenia: switch to it</button>
          ) : (
            <button onClick={() => load(p.preset!.default as string)}>Back to Orbium</button>
          )}
        </div>
      </div>
      <div className="cards">
        <section className="panel">
          <h2>Kernel</h2>
          <p className="note">How strongly each neighbour counts.</p>
          <div className="kernel">
            <GridCanvas width={kernelImage.side} height={kernelImage.side} draw={paintHeat(kernelImage.image)} label="The convolution kernel" />
          </div>
          <dl className="facts">
            <Fact label="Radius">{R}</Fact>
            <Fact label="Neighbours used">{kernel.weight.length}</Fact>
          </dl>
        </section>
        {!life ? (
          <section className="panel">
            <h2>Growth function</h2>
            <p className="note">The weighted neighbourhood u decides how much a cell grows or shrinks.</p>
            <Plot label="Growth as a function of potential" x={[0, 0.5]} y={[-1, 1]} xLabel="potential u" yLabel="growth G(u)"
              yTicks={[-1, -0.5, 0, 0.5, 1]} xTicks={[0, 0.1, 0.2, 0.3, 0.4, 0.5]}
              series={[{ name: "G(u)", color: "var(--amber)", points: growth }]} />
          </section>
        ) : null}
      </div>
    </>
  );
}
