import { useMemo, useState } from "react";
import type { PageProps } from "../App.tsx";
import { paramsOf } from "../data/engines.ts";
import { useDatasets } from "../data/load.ts";
import { Explainer } from "../data/markdown.tsx";
import { bitsRow, ecaRun, ecaTable, randomRow, singleRow, type Boundary } from "../engines/eca.ts";
import { rule90Row } from "../engines/lucas.ts";
import { gardenOfEdenCount, preimageCount } from "../engines/transfer.ts";
import type { EcaAtlas } from "../types/generated/eca_atlas.ts";
import type { ElementaryRulesSchema } from "../types/generated/elementary_rules.ts";
import type { EnginesSchema } from "../types/generated/engines.ts";
import { Fact, Loading, PageHead, Select, Slider } from "../ui/common.tsx";
import { GridCanvas, paintBinary } from "../ui/GridCanvas.tsx";

type Data = [EnginesSchema, ElementaryRulesSchema, EcaAtlas];
type Init = "single" | "random" | "bits";

export function ElementaryPage({ query }: PageProps) {
  const data = useDatasets<Data>("engines", "elementary_rules", "eca_atlas");
  return (
    <>
      <PageHead kicker="Elementary automata" title="1D explorer">
        One row of cells, three neighbours, 256 possible rules. Each new row is drawn below the last, so time runs
        downwards.
      </PageHead>
      <Loading value={data}>{(d) => <Explorer data={d} initialRule={query.get("rule")} />}</Loading>
      <Explainer slug="elementary" />
    </>
  );
}

function Explorer({ data: [engines, rules, atlas], initialRule }: { data: Data; initialRule: string | null }) {
  const p = paramsOf(engines, "elementary");
  const [rule, setRule] = useState(() => {
    const n = Number(initialRule ?? p.rule!.default);
    return Number.isInteger(n) && n >= 0 && n <= 255 ? n : 30;
  });
  const [width, setWidth] = useState(p.width!.default as number);
  const [generations, setGenerations] = useState(p.generations!.default as number);
  const [boundary, setBoundary] = useState(p.boundary!.default as Boundary);
  const [init, setInit] = useState(p.init!.default as Init);
  const [bits, setBits] = useState("1011");
  const [density, setDensity] = useState(p.density!.default as number);
  const [seed, setSeed] = useState(p.seed!.default as number);

  const history = useMemo(() => {
    const first =
      init === "single" ? singleRow(width) : init === "bits" ? bitsRow(bits, width) : randomRow(width, density, seed);
    return ecaRun(first, rule, generations, boundary);
  }, [rule, width, generations, boundary, init, bits, density, seed]);
  const cells = useMemo(() => {
    const out = new Uint8Array(width * history.length);
    history.forEach((row, t) => out.set(row, t * width));
    return out;
  }, [history, width]);

  const info = rules[rule]!;
  const behaviour = atlas.rows[rule]!;
  const table = ecaTable(rule);
  const sameClass = info.equivalence_class ?? [];

  return (
    <>
      <div className="workbench">
        <div className="stage">
          <GridCanvas
            width={width}
            height={generations + 1}
            draw={paintBinary(cells, [244, 189, 106])}
            label={`Space-time diagram of rule ${rule}`}
          />
        </div>
        <div className="panel">
          <div className="row">
            <label className="field">
              <span className="field-label">Rule number</span>
              <input type="number" min={0} max={255} value={rule}
                onChange={(e) => setRule(Math.min(255, Math.max(0, Math.round(Number(e.target.value)) || 0)))} />
            </label>
            <button style={{ alignSelf: "end" }} onClick={() => setRule((rule + 255) % 256)} aria-label="Previous rule">−</button>
            <button style={{ alignSelf: "end" }} onClick={() => setRule((rule + 1) % 256)} aria-label="Next rule">+</button>
          </div>
          <div className="row">
            {[30, 54, 90, 110, 184].map((r) => (
              <button key={r} aria-pressed={rule === r} onClick={() => setRule(r)}>{r}</button>
            ))}
          </div>
          <div className="rule-bits" role="group" aria-label="Rule table: output for each neighbourhood">
            {[7, 6, 5, 4, 3, 2, 1, 0].map((i) => (
              <button key={i} aria-pressed={!!table[i]} onClick={() => setRule(rule ^ (1 << i))}
                aria-label={`Neighbourhood ${i.toString(2).padStart(3, "0")} gives ${table[i]}`}>
                <span className="hood">
                  {[2, 1, 0].map((b) => <i key={b} className={(i >> b) & 1 ? "on" : ""} />)}
                </span>
                <b>{table[i]}</b>
              </button>
            ))}
          </div>
          <div className="row">
            <Select label="Initial state" value={init}
              options={[["single", "One cell"], ["random", "Random"], ["bits", "Typed bits"]]} onChange={setInit} />
            <Select label="Boundary" value={boundary} options={p.boundary!.options as Boundary[]} onChange={setBoundary} />
          </div>
          {init === "bits" ? (
            <label className="field">
              <span className="field-label">Bits, left-aligned</span>
              <input type="text" inputMode="numeric" value={bits} onChange={(e) => setBits(e.target.value.replace(/[^01]/g, ""))} />
            </label>
          ) : null}
          {init === "random" ? (
            <>
              <Slider label="Density" value={density} min={0} max={1} step={0.01} onChange={setDensity} />
              <button onClick={() => setSeed(seed + 1)}>New random row</button>
            </>
          ) : null}
          <Slider label="Width" value={width} min={p.width!.min!} max={1024} onChange={setWidth} />
          <Slider label="Generations" value={generations} min={16} max={1024} onChange={setGenerations} />
        </div>
      </div>

      <div className="cards">
        <section className="panel">
          <h2>Rule {rule}{info.name && info.name !== `Rule ${rule}` ? ` · ${info.name}` : ""}</h2>
          <p className="note">{info.description}</p>
          <dl className="facts">
            <Fact label="Wolfram class">{info.wolfram_class ?? "not labelled"}</Fact>
            <Fact label="Langton's λ">{info.lambda?.toFixed(3)}</Fact>
            <Fact label="Surjective">{info.surjective ? "yes" : "no"}</Fact>
            <Fact label="Reversible">{info.reversible ? "yes" : "no"}</Fact>
            <Fact label="Equivalent rules">
              {sameClass.length > 1
                ? sameClass.filter((r) => r !== rule).map((r, i) => (
                    <span key={r}>{i ? ", " : ""}<a href={`#/eca?rule=${r}`}>{r}</a></span>
                  ))
                : "none"}
            </Fact>
          </dl>
          <h3>Measured behaviour</h3>
          <dl className="facts">
            <Fact label="Damage spreading">{behaviour.damage.toFixed(3)}</Fact>
            <Fact label="Compression">{behaviour.compression.toFixed(3)}</Fact>
            <Fact label="Activity">{behaviour.activity.toFixed(3)}</Fact>
            <Fact label="Density">{behaviour.density.toFixed(3)}</Fact>
            <Fact label="Cluster">{behaviour.cluster + 1} of {atlas.chosen_k}</Fact>
          </dl>
          <p><a href="#/studies?tab=eca">See all 256 rules on the behaviour map</a></p>
        </section>
        <Preimages rule={rule} lastRow={history[history.length - 1]!} />
        {rule === 90 ? <ClosedForm /> : null}
      </div>
    </>
  );
}

const show = (n: bigint) => {
  const s = n.toString();
  return s.length <= 12 ? s : `${s[0]}.${s.slice(1, 4)} × 10^${s.length - 1}`;
};

function Preimages({ rule, lastRow }: { rule: number; lastRow: Uint8Array }) {
  const [target, setTarget] = useState("0010110101");
  const typed = useMemo(() => Uint8Array.from(target, Number), [target]);
  const count = typed.length ? preimageCount(rule, typed) : null;
  const eden = useMemo(() => gardenOfEdenCount(rule, 12), [rule]);
  return (
    <section className="panel">
      <h2>Running backwards</h2>
      <p className="note">
        How many rows, on a ring, turn into this one in a single step? A row with none is a Garden of Eden: it can only
        exist as a starting state.
      </p>
      <label className="field">
        <span className="field-label">Target row (up to 64 cells)</span>
        <input type="text" inputMode="numeric" value={target} maxLength={64}
          onChange={(e) => setTarget(e.target.value.replace(/[^01]/g, ""))} />
      </label>
      <dl className="facts">
        <Fact label="Predecessors of your row">{count === null ? "type a row" : show(count)}</Fact>
        <Fact label={`Predecessors of the last diagram row (${lastRow.length} cells, as a ring)`}>
          {show(preimageCount(rule, lastRow))}
        </Fact>
        <Fact label="Gardens of Eden among all 4096 rows of 12 cells">{eden}</Fact>
      </dl>
    </section>
  );
}

function ClosedForm() {
  const width = 63;
  const rows = 32;
  const cells = useMemo(() => {
    const out = new Uint8Array(width * rows);
    for (let t = 0; t < rows; t++) out.set(rule90Row(t, width), t * width);
    return out;
  }, []);
  return (
    <section className="panel">
      <h2>Rule 90 without simulating</h2>
      <p className="note">
        From one cell, rule 90 draws Pascal's triangle mod 2. By Lucas' theorem each cell can be computed on its own;
        this picture uses only that formula, for the first {rows} rows.
      </p>
      <GridCanvas width={width} height={rows} draw={paintBinary(cells, [185, 162, 255])} label="Sierpinski triangle from the closed form" />
    </section>
  );
}
