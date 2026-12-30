import { useMemo, useRef, useState } from "react";
import { useDatasets } from "../data/load.ts";
import { Explainer } from "../data/markdown.tsx";
import { countTransitions, mapRule, posterior, unidentified } from "../engines/bayes.ts";
import { formatRule, lifeStep, parseRule } from "../engines/lifelike.ts";
import { mulberry32, randomBits } from "../engines/rng.ts";
import { parseRle } from "../engines/rle.ts";
import type { LifelikePatternsSchema } from "../types/generated/lifelike_patterns.ts";
import type { LifelikeRulesSchema } from "../types/generated/lifelike_rules.ts";
import { Fact, Loading, PageHead, Select, Slider } from "../ui/common.tsx";
import { GridCanvas, paintBinary } from "../ui/GridCanvas.tsx";

type Data = [LifelikeRulesSchema, LifelikePatternsSchema];

export function InferencePage() {
  const data = useDatasets<Data>("lifelike_rules", "lifelike_patterns");
  return (
    <>
      <PageHead kicker="The arrow reversed" title="Which rule did this?">
        Show a grid and the grid one step later. Each cell is evidence about one entry of the rule's table, and the
        page counts it up as you draw.
      </PageHead>
      <Loading value={data}>{(d) => <Detective data={d} />}</Loading>
      <Explainer slug="inference" />
    </>
  );
}

const SIZES = ["16", "32", "64"] as const;

interface Observation {
  x0: Uint8Array;
  x1: Uint8Array;
}

function Detective({ data: [rules, patterns] }: { data: Data }) {
  const [secretId, setSecretId] = useState("life");
  const [mystery, setMystery] = useState(false);
  const [size, setSize] = useState(32);
  const [seed, setSeed] = useState(1);
  const [x0, setX0] = useState(() => randomBits(32 * 32, 0.5, 1));
  const [eps, setEps] = useState(0);
  const [kept, setKept] = useState<Observation[]>([]);
  const brush = useRef(1);
  const secret = rules.find((r) => r.id === secretId)!;

  // What the hidden rule does to x0, with each output bit flipped with probability eps.
  const x1 = useMemo(() => {
    const out = lifeStep(x0, size, size, parseRule(secret.rulestring), "wrap");
    const random = mulberry32(seed * 7919 + kept.length);
    if (eps > 0) out.forEach((v, i) => random() < eps && (out[i] = 1 - v));
    return out;
  }, [x0, size, secret, eps, seed, kept.length]);

  const { counts, p } = useMemo(() => {
    const pairs = [...kept, { x0, x1 }].map((o): [Uint8Array, Uint8Array] => [o.x0, o.x1]);
    const counts = countTransitions(pairs, size, size, "wrap");
    return { counts, p: posterior(counts, eps) };
  }, [kept, x0, x1, size, eps]);

  const inferred = p ? formatRule(mapRule(p)) : null;
  const unknown = p ? unidentified(p) : [];

  const fresh = (grid: Uint8Array) => {
    setSeed(seed + 1);
    setX0(grid);
  };
  const reset = (next: { size?: number; grid?: Uint8Array } = {}) => {
    const n = next.size ?? size;
    setSize(n);
    setKept([]);
    fresh(next.grid ?? randomBits(n * n, 0.5, seed + 1));
  };
  const glider = () => {
    const pattern = parseRle(patterns.find((q) => q.id === "glider")!.rle);
    const grid = new Uint8Array(size * size);
    const at = Math.floor(size / 2) - 1;
    for (const [r, c] of pattern.cells) grid[(at + r) * size + at + c] = 1;
    reset({ grid });
  };
  const paint = (x: number, y: number, start: boolean) =>
    setX0((grid) => {
      const i = y * size + x;
      if (start) brush.current = grid[i] ? 0 : 1;
      const next = grid.slice();
      next[i] = brush.current;
      return next;
    });

  const pickSecret = (id: string) => {
    setSecretId(id);
    setMystery(false);
    setKept([]);
  };
  const pickMystery = () => {
    setSecretId(rules[Math.floor(Math.random() * rules.length)]!.id);
    setMystery(true);
    setKept([]);
  };

  return (
    <>
      <div className="row">
        <Select label="Hidden rule" value={mystery ? "" : secretId}
          options={[...(mystery ? [["", "Mystery rule"] as [string, string]] : []), ...rules.map((r) => [r.id, `${r.name} (${r.rulestring})`] as [string, string])]}
          onChange={pickSecret} />
        <button style={{ alignSelf: "end" }} onClick={pickMystery}>Pick a mystery rule</button>
        {mystery ? <button style={{ alignSelf: "end" }} onClick={() => setMystery(false)}>Reveal</button> : null}
      </div>

      <div className="pair">
        <figure>
          <figcaption>Before (draw on it)</figcaption>
          <GridCanvas width={size} height={size} draw={paintBinary(x0, [118, 228, 195])} onCell={paint} label="Observed grid before the step. Drag to draw." />
        </figure>
        <figure>
          <figcaption>One step later{eps > 0 ? ", with noise" : ""}</figcaption>
          <GridCanvas width={size} height={size} draw={paintBinary(x1, [244, 189, 106])} label="Observed grid one step later" />
        </figure>
      </div>

      <div className="row">
        <button onClick={() => reset()}>New random grid</button>
        <button onClick={glider}>Lone glider</button>
        <button onClick={() => reset({ grid: new Uint8Array(size * size) })}>Empty grid</button>
        <button onClick={() => { setKept([...kept, { x0, x1 }]); fresh(randomBits(size * size, 0.5, seed + 1)); }}>
          Keep this pair, add another
        </button>
        <span className="note" role="status">{kept.length + 1} observed pair{kept.length ? "s" : ""}</span>
      </div>
      <div className="row">
        <Select label="Grid" value={String(size) as (typeof SIZES)[number]} options={SIZES.map((s) => [s, `${s} × ${s}`] as [(typeof SIZES)[number], string])}
          onChange={(v) => reset({ size: Number(v) })} />
        <Slider label="Output noise ε" value={eps} min={0} max={0.3} step={0.01} onChange={(v) => { setEps(v); setKept([]); }} />
      </div>

      <section className="panel posterior">
        <h2>What the evidence says</h2>
        {p ? (
          <>
            <dl className="facts">
              <Fact label="Most probable rule">{inferred}</Fact>
              <Fact label="Table entries still undecided">{unknown.length} of 18</Fact>
              <Fact label="Hidden rule">{mystery ? "?" : secret.rulestring}</Fact>
              <Fact label="Verdict">
                {mystery ? "reveal to check" : unknown.length ? "not enough evidence yet" : inferred === secret.rulestring ? "recovered exactly" : "wrong so far"}
              </Fact>
            </dl>
            {["Birth (dead cell)", "Survive (live cell)"].map((label, s) => (
              <div key={label}>
                <h3>{label}: probability the next state is alive, by live neighbours</h3>
                <ol className="bars">
                  {Array.from({ length: 9 }, (_, n) => {
                    const value = p[9 * s + n]!;
                    const seen = counts.total[9 * s + n]!;
                    return (
                      <li key={n} className={value === 0.5 ? "unknown" : ""} title={`P = ${value.toFixed(3)}, seen ${seen} times`}
                        aria-label={`${n} neighbours: probability ${value.toFixed(2)}, seen ${seen} times`}>
                        <span className="bar"><i style={{ height: `${100 * value}%` }} /></span>
                        <b>{n}</b>
                        <small>{seen}×</small>
                      </li>
                    );
                  })}
                </ol>
              </div>
            ))}
            <p className="note">
              Grey bars at one half were never observed (or the evidence is exactly balanced): the data cannot identify
              them. The number under each bar is how many cells tested that entry.
            </p>
          </>
        ) : (
          <p className="error" role="alert">These observations contradict every life-like rule.</p>
        )}
      </section>
    </>
  );
}
