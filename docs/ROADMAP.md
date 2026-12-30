# Roadmap

Nothing here is promised. Items are grouped by how much they would add.

## Next

- **Keep the website up to date.** The static site in `web/` is online at <https://gautamp45.github.io/Cellular-Automaton/>: a 1D explorer, a 2D playground, the rule atlas, Lenia, a neural CA lab, rule recovery and the study pages. The GitHub Pages workflow (`.github/workflows/pages.yml`) only runs by hand, so run it after a change to `web/` or `content/`.
- **Replace the borrowed neural CA models, and train with several seeds** ([plan P14](plan/P14-nca-retraining.md)). The training code, targets and configs are ready; the runs haven't been done. Every current model was trained once, so differences between filters or losses may partly be training luck. This is the largest gap in the results. The new targets have real transparency; the current ones fill a square.

## Research questions

- **Learnability over more than one step.** Springer and Kenyon found that learning Life gets much harder when the network must predict several steps ahead. The study here covers one step only.
- **Non-totalistic rules.** With mirror and rotation symmetry but no neighbour counting there are 2¹⁰² two-state 3 × 3 rules. They cannot be enumerated, so this is where learned inference would beat exhaustive search.
- **Reversibility.** The elementary analysis uses the Amoroso–Patt pair graph to decide which 1D rules are injective. The method extends to 1D rules with larger neighbourhoods. In two dimensions the question is undecidable in general (Kari, 1994).
- **Isotropic neural CA.** Mordvintsev, Randazzo and Fouts (2022) grow asymmetric images with isotropic filters by starting from a structured seed. Trying that would test the explanation given here for why the symmetric filters failed.

## New engines

- **Larger than Life:** life-like rules with a bigger neighbourhood, a step between Life and Lenia.
- **Texture neural CA:** Niklasson and others (2021), trained on a style loss instead of a target image.
- **WebGPU neural CA:** the update is two small matrix products per cell, a good fit for a compute shader.
