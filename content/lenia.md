---
title: Lenia
page: lenia
order: 3
---
Life has two kinds of cell, alive and dead. Lenia, created by Bert Wang-Chak Chan, asks what happens when everything becomes smooth.

A cell now holds any value between 0 and 1. Instead of counting eight neighbours, it takes a weighted average over a ring around it. A *growth function* then decides whether the cell should gain or lose a little: it gains when the average is close to a preferred value, and loses otherwise. Time is smooth too, because each step changes a cell only slightly.

With the right settings, stable creatures appear. The best known is Orbium, a small round glider. In our tests it keeps its shape and its total mass for hundreds of steps while it moves across the grid.

## What the controls do

- **R** is the radius of the ring, in cells.
- **T** is the number of steps per unit of time. With a larger T, each step changes the cells less.
- **μ** is the average at which a cell grows best.
- **σ** is how far from μ the average may be before the cell starts to shrink.

Orbium is fragile. It lives at μ = 0.15 and σ = 0.015. In our runs, raising μ to 0.16 or lowering σ to 0.013 made it die out within 400 steps, while μ = 0.14 and σ = 0.017 left it alive.

## Life is a Lenia

Give Lenia a square kernel, a growth function with hard steps and a time step of one, and it becomes Conway's Life exactly. We checked this on 20 random grids: every cell matched.
