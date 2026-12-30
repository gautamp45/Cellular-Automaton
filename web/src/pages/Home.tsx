import { useMemo, useState } from "react";
import { Explainer } from "../data/markdown.tsx";
import { ecaRun, singleRow } from "../engines/eca.ts";
import { GridCanvas, paintBinary } from "../ui/GridCanvas.tsx";
import { PageHead } from "../ui/common.tsx";

const CARDS = [
  { href: "#/eca", kicker: "One dimension", title: "1D explorer", color: "var(--amber)", text: "All 256 elementary rules: toggle bits, watch space-time diagrams, and count the ways to run them backwards." },
  { href: "#/life", kicker: "Two dimensions", title: "Life-like playground", color: "var(--mint)", text: "Draw, load patterns, edit birth and survival rules, and compare the mean-field prediction with what happens." },
  { href: "#/atlas", kicker: "Rule space", title: "Atlas of 131,072 rules", color: "var(--sky)", text: "Every B0-free life-like rule placed by its behaviour. Pick a dot and run it." },
  { href: "#/nca", kicker: "Learned rules", title: "Neural CA lab", color: "var(--violet)", text: "A tiny network in every cell grows an image from one seed. Damage it and watch it repair." },
  { href: "#/lenia", kicker: "Continuous states", title: "Lenia", color: "var(--amber)", text: "Smooth kernels and gradual growth. Watch Orbium glide, then see Life as a special case." },
  { href: "#/infer", kicker: "The arrow reversed", title: "Rule inference", color: "var(--coral)", text: "Show a grid and its successor, and watch the evidence pin down the rule that made it." },
  { href: "#/studies", kicker: "Results", title: "Studies", color: "var(--mint)", text: "Behaviour classes, neural CA ablations, gradient descent against brute force, and rules as networks." },
];

function Banner() {
  const [rule, setRule] = useState(30);
  const history = useMemo(() => ecaRun(singleRow(241), rule, 90, "dead"), [rule]);
  const cells = useMemo(() => Uint8Array.from(history.flatMap((r) => Array.from(r))), [history]);
  return (
    <figure className="banner">
      <GridCanvas width={241} height={91} draw={paintBinary(cells, [118, 228, 195])} label={`Elementary rule ${rule} grown from one cell`} />
      <figcaption className="row">
        <span className="note">Rule {rule}, grown from a single cell in your browser.</span>
        {[30, 90, 110].map((r) => (
          <button key={r} aria-pressed={rule === r} onClick={() => setRule(r)}>Rule {r}</button>
        ))}
      </figcaption>
    </figure>
  );
}

export function Home() {
  return (
    <>
      <PageHead kicker="Cellular automata, in your browser" title="From hand-written rules to learned rules">
        Four generations of the same idea, then the question run backwards. Every simulation here runs on your machine;
        the data and results come from the Python package that serves as the reference.
      </PageHead>
      <Banner />
      <div className="cards">
        {CARDS.map((c) => (
          <a className="card" href={c.href} key={c.href} style={{ borderTopColor: c.color }}>
            <p className="kicker" style={{ color: c.color }}>{c.kicker}</p>
            <h2>{c.title}</h2>
            <p>{c.text}</p>
          </a>
        ))}
      </div>
      <Explainer slug="intro" title={false} />
      <Explainer slug="about" />
    </>
  );
}
