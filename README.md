# hdopt: a simplified reference framework for geometry-weighted hybrid D-optimal sampling

This repository contains the core algorithm of our study in a form that can be read and
re-run. It covers the Matérn Gaussian-process covariance, the distance-based priority
weights, the hybrid D-optimal objective, greedy selection from a fixed pilot set, three
baselines, a synthetic example and a small test suite.

It is a framework, not a reproduction package. It runs on synthetic data and cannot
reproduce the tables in the paper. No field data are included, and the candidate and
pilot handling and the metric evaluation are simplified, so the numbers here are not
comparable with the paper's.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run the example

```bash
python examples/run_demo.py
```

Output on a synthetic 12 x 12 grid with k = 20, pilot = 8 and a top-left pivot:

```
method                      wRMSE  recall@10%  holdout  coverage
----------------------------------------------------------------
hybrid (alpha=0.5)         0.0433       0.800    0.667     0.133
A-optimal                  0.0443       0.800    0.667     0.133
uniform random             0.0463       0.867    0.667     0.267
nearest neighbour          0.1338       0.667    1.000     0.133

Design size: 20 | pilot: 8 | candidates: 107 | hold-out: 29
```

The table shows the mechanics of the criterion applied to one synthetic field. It is
not a performance result: the ranking changes with the generator, the split and the
grid spacing, and the differences on a single surface are not meaningful.

## Test

```bash
pytest -q
```

The suite checks the kernel and posterior against closed-form values, the greedy
invariants (fixed pilot, deterministic tie-breaking, monotone objective, no hold-out
leakage), the metric definitions on hand-computed examples, and the tile rule described
below.

## The tile reference value

Each analysis cell is one 224 x 224 pixel tile, so its area is 224 * 224 = 50,176
pixels. The reference value of a cell is the number of pixels carrying the disease
label divided by 50,176. The denominator is the whole tile and not the number of
vegetation or valid pixels, so the value does not change when part of a tile is masked
out.

`hdopt.synthetic.tile_class_fraction` implements the rule and rejects any tile that is
not 224 x 224. `tests/test_tile_denominator.py` pins it down on synthetic masks.

## Priority weights

Two pivot orientations are used, top_left and bottom_right. For a given orientation the
pivot is the valid cell nearest that corner of the field. With d_v the distance from a
cell to the pivot and d_bar the mean of d_v over the valid cells,

```
w_tilde_v = 1 + d_v / d_bar           (Equation 4)
w_v       = w_tilde_v / mean(w_tilde)
```

The weights have mean one and increase with distance from the pivot, so a top-left
pivot assigns greater priority towards the bottom-right of the field, and the reverse
holds for a bottom-right pivot. The pivot is the distance origin and not the location
of maximum priority: the weight there is 0.5, the minimum of the vector.

The vector is computed once on the full valid grid and then indexed with the pilot,
candidate and hold-out sets. Computing it on a subset would change d_bar and the
normalisation constant.

## Design criterion

`F0(S) = 0.5 * log det(I + sigma_n^-2 * A_S)` is the unweighted information of the
observation set `S`; `F_W(S)` applies the priority weights `w` to the same block, as
`0.5 * log det(I + sigma_n^-2 * W^{1/2} A_S W^{1/2})`. The two are mixed as
`Phi_alpha = alpha * F0 + (1 - alpha) * F_W`, so `alpha = 0` is the weighted-only case
and `alpha = 1` the unweighted D-optimal case. The greedy step starts from the pilot
cells `P` and adds the cell with the largest marginal gain until the budget is met.
Because `P` is fixed, the greedy guarantee refers to the additional set `D` and not
to `P`.

## Differences from the study

Not everything in the production pipeline is reproduced here. Kernel hyperparameters are
fixed constants rather than estimated from data. The candidate set, the pilot set and
the hold-out split come from the example rather than from the study's design. Three
baselines are included, not the full set of methods compared in the paper. The metrics
are computed on one synthetic field with a single 10 % hotspot definition. For these
reasons the numbers here cannot be compared with the paper's tables.

## Layout

```
src/hdopt/geometry.py    priority weights
src/hdopt/gp.py          Matérn-3/2 kernel, posterior, log-determinant information
src/hdopt/design.py      hybrid greedy design
src/hdopt/baselines.py   A-optimal, uniform, nearest neighbour
src/hdopt/metrics.py     wRMSE, hotspot recall (full and hold-out), direct coverage
src/hdopt/synthetic.py   tile rule, synthetic fields, deterministic split
examples/run_demo.py     end-to-end example
tests/                   unit tests
```

## Data

The empirical results in the paper were obtained on a public dataset that is not
redistributed here. This repository runs on synthetic fields generated by
`hdopt.synthetic`. It contains no imagery, masks, coordinates or derived cell tables
and claims no field validation.

## License

MIT. See `LICENSE`.

## Citation

If you use this framework, cite the accompanying paper (see `CITATION.cff`) and the
release tag of this repository.
