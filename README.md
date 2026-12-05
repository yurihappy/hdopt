# hdopt: geometry-weighted hybrid D-optimal sampling for field scouting

Code and derived data for the manuscript on geometry-weighted hybrid D-optimal
sampling in UAV-based field scouting.

## Contents

- `src/hdopt/`: the method. Matern-3/2 Gaussian-process covariance, priority
  weights from the distance to a pivot cell (Eq. 4), the hybrid D-optimal
  criterion, greedy construction with a fixed pilot set, three baselines and the
  evaluation metrics.
- `data/cell_table_533.csv`: derived reference table for the 533 analysis cells,
  with tile origin, class-4 cover ratio, NDVI, NDRE and the hold-out flag.
- `data/split_indices.json`: candidate and hold-out identifiers.
- `scripts/reproduce_table2.py`: recomputes the k = 40 metrics of Table 2 from the
  derived table.
- `tests/`: 28 unit tests for the framework.

## Reproducing Table 2

```
pip install -r requirements.txt
python scripts/reproduce_table2.py
```

```
               wrmse    rmse  recall10  recall10_holdout  coverage
pivot
bottom_right  0.0979  0.1008    0.4352            0.4091    0.1111
top_left      0.1051  0.1098    0.3241            0.3636    0.0185
```

Values are medians over the ten paired seeds at k = 40 and match the numbers
printed in the manuscript. Runtime is about 15 s.

## Framework demo

```
pip install -e .
python examples/run_demo.py
pytest -q
```

The demo runs the same criterion on a synthetic 12 x 12 field, so the mechanics
can be checked without the study data.

## Scope

The original orthomosaic and the class-4 masks are third-party data and are not
redistributed here. They remain available from the source dataset (Suiçmez et al.,
Zenodo v2.1, doi:10.5281/zenodo.22062459, CC BY 4.0). The fitted calibration runs,
the per-seed records behind the remaining tables and the robustness experiments
need those images; they are available from the corresponding author on request.

## Licence and citation

Code is released under the MIT licence (see `LICENSE`).

The derived table and the split identifiers in `data/` are released under CC BY 4.0
(<https://creativecommons.org/licenses/by/4.0/>). They were derived from the source
dataset (Suiçmez, Yılmaz and Kahraman, UAV-Based Multispectral Maize Dataset for
Water Stress 2025 and Common Rust 2025 Detection, Zenodo v2.1,
doi:10.5281/zenodo.22062459, CC BY 4.0). Each row is one 224 x 224 px tile, and
`severity_class4_ratio` is the number of class-4 pixels divided by 50,176; the
`ndvi` and `ndre` columns follow the severity convention of the analysis code,
1 minus the clipped mean index, and no script depends on them. No imagery and no
class-4 masks are redistributed.

Citation details are in `CITATION.cff`.
