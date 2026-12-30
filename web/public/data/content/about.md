---
title: About this project
page: about
order: 7
---
cellauto is a Python package and a website about cellular automata. The Python side is the reference: it holds the rules, the trained models and the experiments, and writes everything to a folder of plain files. The website reads those files and runs the simulations in your browser. There is no server.

Because the simulations exist twice, once in Python and once in the browser, the two are kept in step with shared test cases: the browser version has to reproduce the Python results.

## How far to trust the results

- Every chart comes from a results file in the repository, with the command that made it.
- Most intervals are 95% confidence intervals, and the text says what they cover.
- **Each neural cellular automaton was trained only once.** Differences between those models may partly be training luck.
- The neural models draw pictures taken from a medical image collection. They are demonstrations and have no medical use.

## Credits

The project began in 2023 as university research at NMIMS. In October 2026 it was rebuilt as a tested package using Claude Code.

- **Lenia** is by Bert Wang-Chak Chan. The creatures here come from his Chakazul/Lenia repository (MIT licence).
- **Neural cellular automata** follow *Growing Neural Cellular Automata* by Mordvintsev, Randazzo, Niklasson and Levin (Distill, 2020).
- **The neural CA models** are mostly not ours. 24 of the 25 and their target images come from Erik Helmut's [erikhelmut/neural-cellular-automata](https://github.com/erikhelmut/neural-cellular-automata). We wrote the evaluation, the training code for the models that will replace them, and the version that runs in your browser.
- **Target images** come from MedMNIST.
- **The learnability study** was inspired by Springer and Kenyon, *It's Hard for Neural Networks To Learn the Game of Life* (2020).
