---
title: From hand-written rules to learned rules
page: home
order: 0
---
Cellular automata are grids of simple cells that all follow the same local rule. Each cell looks only at its neighbours, and yet the grid as a whole can grow triangles, launch gliders, or repair a damaged picture.

This project follows one idea through four generations of the model:

- **Elementary automata** live on a line. There are only 256 rules, so every one can be studied.
- **Life-like automata** live on a grid. Conway's Game of Life is one of 262,144 rules, and an atlas here maps 131,072 of them.
- **Lenia** replaces on and off with smooth values, and its creatures glide instead of blinking.
- **Neural cellular automata** replace the hand-written rule with a small neural network, trained until a single cell grows into a picture.

Then the arrow is reversed. Given what a system did, can we recover the rule behind it? And can a neural network learn the rules of Life from examples?

Everything runs in your browser. The numbers and charts come from experiments run beforehand in Python, and each page says how they were measured and where they stop being reliable.
