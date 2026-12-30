import type { ComponentType } from "react";
import type { PageProps } from "../App.tsx";
import { PageHead } from "../ui/common.tsx";
import { EcaMap } from "./studies/EcaMap.tsx";
import { InferenceStudyView } from "./studies/InferenceStudy.tsx";
import { Learnability } from "./studies/Learnability.tsx";
import { NcaStudy } from "./studies/NcaStudy.tsx";
import { ReluDemo } from "./studies/Relu.tsx";

const TABS: { id: string; nav: string; title: string; lede: string; component: ComponentType }[] = [
  { id: "eca", nav: "1D behaviour", title: "Can behaviour recover Wolfram's classes?", component: EcaMap,
    lede: "All 256 elementary rules, grouped by measured behaviour without using any hand-assigned labels." },
  { id: "nca", nav: "Neural CA", title: "What makes a neural CA work?", component: NcaStudy,
    lede: "Every trained model, evaluated over many random firing patterns: filters, losses and damage training." },
  { id: "inference", nav: "Inference", title: "Gradient descent against brute force", component: InferenceStudyView,
    lede: "How often can a rule be recovered by descending a differentiable simulator, as the rollout gets longer?" },
  { id: "relu", nav: "Rule as network", title: "Every rule is a small network", component: ReluDemo,
    lede: "Count the neighbours, add half the cell, and a handful of ReLU units computes the next state exactly." },
  { id: "learnability", nav: "Learnability", title: "Can a network learn Life?", component: Learnability,
    lede: "An exact solution exists. Whether training finds it is a separate question." },
];

export function StudiesPage({ query }: PageProps) {
  const tab = TABS.find((t) => t.id === query.get("tab")) ?? TABS[0]!;
  const View = tab.component;
  return (
    <>
      <PageHead kicker="Studies" title={tab.title}>{tab.lede}</PageHead>
      <div className="tabs" role="navigation" aria-label="Studies">
        {TABS.map((t) => (
          <a key={t.id} href={`#/studies?tab=${t.id}`} aria-current={t === tab ? "page" : undefined}>{t.nav}</a>
        ))}
      </div>
      <View />
    </>
  );
}
