---
title: Can a network learn Life?
page: learnability
order: 6
---
A tiny neural network can play Conway's Life perfectly. We know because we can write one down: four hidden units are enough, with weights worked out from the rule. But could the network find such weights by itself, just by looking at examples?

## The experiment

We trained networks of eight sizes, from 4 to 64 hidden units. Each saw random boards together with the next step of Life, and adjusted its weights by gradient descent. Every size was tried from 30 random starts. A run counts as a success only if the trained network gets every cell of 1000 new boards right.

## What we found

**Usually it works, even at the smallest size.** With 4 hidden units, 21 of 30 runs learned Life. With 6 or 8 units it was 29 of 30, and from 12 units on every run succeeded. Larger networks also got there in fewer steps.

**Success was complete.** A cell and its neighbours can form only 512 patterns. Every successful network was right on all of them, so it plays Life correctly on any grid.

**Failure was nearly total.** Most failed runs did about as well as always answering "dead", which is right for 83% of cells.

**Starting close to the answer helps, up to a point.** We also started from the known solution with noise added. Training repaired small noise every time. With noise as large as the filter weights themselves, only 14 of 30 runs recovered.

## What this does not show

Four units is not the smallest possible size. If only the side of a threshold counts, two units can do it. The test also covers one step of Life, one network design and one learning rate.

The question comes from Springer and Kenyon (2020), who found it much harder to learn several steps at once. Our setup differs from theirs, so the percentages cannot be compared directly.
