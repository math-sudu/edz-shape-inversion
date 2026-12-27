# Reproducing the tunnel support monitoring study

Run the commands from the directory containing `code/` and `results/`.
The tested environment uses Python 3.13.7, NumPy 2.4.4, SciPy 1.16.2,
Shapely 2.1.2 and threadpoolctl 3.6.0. The calculations run on the CPU.
For a new Python environment, install the numerical dependencies with

```text
python -m pip install numpy==2.4.4 scipy==1.16.2 shapely==2.1.2 threadpoolctl==3.6.0
```

The package includes the 84 measurements, the six-centre support
geometry, the fitted maps and the contours excluded from the test
samples. To reproduce the choice of P from the supplied calibration
and then read the 36 independent comparisons in Table 5 from the
supplied CSV, run

```text
python code/reproduce_pinn.py placement
python code/reproduce_pinn.py table5
```

The `placement` command fits the polynomial response surface, evaluates
all 560 layouts and reports the 70 qualifying layouts and the selected
arc lengths. The `all` command refits relative stiffness and loading,
regenerates the fields and inversions, selects P and X, and runs both
survey samples, including the comparisons in Table 5.
To keep existing results, first make an
[isolated copy](#isolated-local-replay). Run the full calculation and
the tests from the chosen project root with

```text
python code/reproduce_pinn.py all
python -m unittest discover -s code/tests -p "test_wall*.py"
python -m unittest discover -s code/tests -p "test_primary_ring.py"
python -m unittest discover -s code/tests -p "test_cavity_trials.py"
```

The driver limits BLAS to one thread per process. Use the same setting
when running separate programs. The [settings](SETTINGS.md) describe
the measurement conventions, loading, numerical tolerances and error
metrics. Calculation outputs are relative to
`results/wall/` unless a different path is given.

## Free-cavity trials

To repeat the paired tests of the four- and eight-channel layouts, run

```text
python code/reproduce_pinn.py cavity
```

This separate calculation uses the map coefficients, endpoint coordinates
and covariance in `results/manuscript_inputs/`. It generates elastic
observations and fits a 32-feature mixed PINN. The [sampling settings](SETTINGS.md#free-cavity-trials)
give the shape order, noise draws and indices of the 16 equipment-matched
layouts. The program writes three files under `results/cavity/`.

| File | Contents |
|---|---|
| `targets.csv` | Seven coordinates for each of the 16 contours |
| `layouts.csv` | Channel numbers for B, I, U and each random layout, with its index in the matched pool |
| `trials.csv` | Target, noise draw, layout, RMS contour error in mm and convergence indicator |

Pair the rows by target and noise draw. B, I and U share all 256 trials.
The 16 matched layouts and I share the 64 trials with draw indices 0–3.
The reported means include the terminal estimates of fits that reached
the evaluation limit. The command prints the means and counts for both
comparisons.

## Isolated local replay

Run `python code/reproduce_pinn.py export NEW_DIRECTORY` to copy the
sources, tests, numerical inputs and Table 5 comparisons to a new
directory. The destination must not already exist. In that directory
the commands above run with the
supplied maps and observations. To refit the maps and regenerate the
survey catalogue and the exterior checks first, run

```text
python code/export_pinn_inputs.py --rebuild-geometry --use-field-csv
```

The option `--use-field-csv` keeps the 84 observations in
`results/shaft_inputs/field_measurements.csv` unchanged. The `day`
column gives elapsed days from the first survey of the section.

## Field measurements, calibration and validation

Run individual programs with `python code/NAME.py`. Each group below
lists the steps in dependency order. Replace N in `--workers N` with
the number of parallel processes.

1. `wall_windows.py` uses the recorded observation days for each
   channel. In `windows.json`, the first and last complete surveys
   between primary ring closure and structural invert casting fall on
   days 16 and 30. The four entries of `change_mm` give the net
   shortenings of the upper, middle and lower chords and crown settlement.
2. `wall_calibration.py` reads the same measurements and calls the same
   interval function. At the design contour it fits the relative axial
   stiffness and three load weights. In `calibration.json`, `mechanics.eta_A`
   and `eta_I` are the dimensionless stiffnesses, linked by the strip
   thickness. In `joint_fit`, `modulus_MPa` is the search coordinate E*
   and `fractions` are h, v and b for the design stress scales. The columns
   of `response_mm` correspond to these weights. The `lower_chord` entry
   gives the coefficients in channel order (upper, middle, lower, crown),
   their measured combination in mm and the response per unit of b−h
   in Section 3.2. The transition uses the foot
   arc and the specified horizontal resultant. The script writes η_A,
   Poisson's ratio, the radial reference scale, the normalized quintic
   load and the generating amplitude to `results/shaft_inputs/wall_model.json`.
   The field solvers use `edzshape.wall_case.case()` to recover the
   dimensional inputs as described in [Loads and scaling](SETTINGS.md#loads-and-scaling).
3. `wall_validation.py --workers N` checks the mixed fields and their
   derivatives against the independent Laurent solution at five shapes.
   Read `validation/` for the field arrays, map orders, interface
   resolutions, training widths and central differences.
4. `wall_transfer_fits.py --workers N` uses those five shapes to test
   recovery on the seven nominal targets. `validation/fits.csv` gives
   the effect of refining the frame and the load transfer.

## Local information and noiseless recovery

The noiseless comparisons use the seven original targets.

1. `wall_targets.py --workers N` generates 64 distinct reference shapes
   and their coupled Laurent fields. `targets/shapes.csv` indexes
   `targets/truth.npz`. All target indices start at zero.
2. `wall_assessment.py` uses the stored validation derivatives and
   trains the network at the 64 shapes. It computes local spectra for
   independent combinations of the observations, including derived
   lengths with their full covariance. Use `information/origin.csv` for
   the design contour. The `exposed,xy` row gives the cosine of the
   scale and amplitude responses and the correlation of the two
   estimates at the seven original positions. For the spectra and
   physical shape directions at each contour, use
   `information/exposed_spectra.npz`.
3. `wall_resolution.py --workers N` computes responses to finite 50 mm
   changes in the first and seventh shape directions. It records the
   effect of the stiffness ratio and Poisson's ratio on shape resolution in
   `information/nuisance.csv`.
4. `wall_recovery.py --workers N` fits the 64 shapes with unknown load
   amplitude from three starting points. To repeat one start use,
   for example, `python code/wall_recovery.py --suite clean_minus`.
5. `wall_retraining.py --workers N` varies the hidden features and
   collocation points for 16 of the same target shapes.
6. `wall_statistics.py` requires all three starts and the retraining
   results. It rebuilds `recovery/estimates.csv`, `initial.csv` and
   `seeds.csv` from the saved fits. Select one `start`, `layout` and
   `group` at a time in `estimates.csv`. Use `initial.csv` for the
   three endpoints for each target and `seeds.csv` for variation
   across the three training seeds. For the seven-target coordinate
   result, filter `estimates.csv` to `layout=xy` and include both
   groups at all three starts. The six rows cover 192 fits. The sum
   of `failed` is zero and the largest `boundary_mm_max` is 0.00491 mm.

## Restoring spatial results

Run the Python examples from `code/` after computing the required fits.
The first example returns both the fitted and independent fields for
shape 3, along with derivatives and an optional dense exterior grid.

```python
from wall_replay import restore

field = restore("clean", "xy", 3, dense=True)
predicted = field["target_mm"][field["holdout"]]
reference = field["reference_target_mm"][field["holdout"]]
rock_error = field["u_error_mm"]
rock_response = field["du_mm"]
stress_error = field["dense_stress_error_MPa"]
other_start = restore("clean_minus", "distances", 42)
other_seed = restore("clean", "xy", 0, seed=2026122012)
```

Use `replay(target, q, amplitude, dense=False)` from the same module for
an arbitrary estimate under the calibrated mechanics. Pass the absolute
amplitude s. Each returned `release` array gives k, the excess horizontal
ratio, the lower and upper transition heights in metres and the vertical
ratio, in that order. The default `points_per_set` is 288. For file
output use `python code/wall_replay.py --help`
from the project root.

## Survey design and validation

After the preceding steps, set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS
and OMP_NUM_THREADS to 1. From the project root run

```text
python code/wall_response.py
python code/wall_placement.py --workers 28
python code/wall_xiang.py
python code/wall_network.py
python code/wall_network_trial.py --workers 32
python code/wall_network_results.py
python code/wall_holdout.py --workers 30
python code/reproduce_pinn.py table5
python code/wall_network_check.py
python code/wall_network_cost.py
python code/wall_mesh.py --workers 28
```

The [design and validation settings](SETTINGS.md#survey-design-and-validation)
specify the measurement precision, angular and range profiles,
comparison rules and random seeds. The two samples share the response
surface, survey catalogue and reconstruction algorithm.

### Selecting P for the nine-target survey

The first two commands above reproduce `python code/reproduce_pinn.py placement`.
The first fits the polynomial at 129 contours. The second generates
the [development sample](SETTINGS.md#nine-target-layout-p) and writes
the results to `network/placement.npz`. The following commands show
the number of qualifying layouts and the three intermediate arc
lengths on each side of the crown in metres.

```python
import numpy as np

with np.load("results/wall/network/placement.npz") as p:
    row = int(p["selected"])
    print(p["eligible"].sum(), row, p["arc_m"][row, 1:-1])
```

The result is 70 qualifying layouts and row 189 (zero-based), with
arc lengths 1.2, 7.2 and 9.6 m. The scalar `uniform` identifies the row
for uniform spacing U. The axes of `expected`, `gain` and `se` are
layout, instrument profile and error metric, in the order given by
`ids`, `profiles` and `metrics`. The arrays give the mean error, its
reduction relative to U and the paired standard error of that reduction
in mm. `wall_network.py` reads the selected row of `ids`
for P and writes its nine target indices to `network/plans.json` for
both survey samples.

### Table 5. Nine-target placement

`wall_holdout.py` reads the fixed layouts from `network/plans.json` and
uses the uniform random sampling rule for R. It excludes the shapes in
`network/truth.npz` and their reflections before testing the four
layouts at e = 0.10 mm. It uses seeds 9355101, 9355102 and 9355103 for
shapes, measurement errors and random placements, respectively.
The positions of P remain fixed throughout this independent test.
`holdout/truth.npz` stores the random layout indices in `random_9`,
one per shape and noise realization.

The `table5` command reads
`results/wall/holdout/paired.csv` both in the supplied
package and after regeneration. Each row compares `P_9` with `U_9`,
`R_9` or `X_9` under one of TS60, MS60, S9HP and S6HP.
`boundary_mm`, `heldout_mm` and `rock_mm` denote RMS errors in the
contour and in displacement at the 12 reserved intrados positions and
240 fixed rock points. The percentage reduction in mean error uses the
indicated control as its denominator. Read `percent` and the pointwise
95% limits `percent_lo` and `percent_hi` to two decimal places.

### Table 4, Figure 11, survey precision and computation time

The following files are under `results/wall/network/`
unless otherwise indicated.

1. The vectors in `geometries.npz` identify contours excluded from
   the test sample, together with their reflections. `response.npz`
   holds the 129 shapes used for the polynomial fit, the wall and
   rock coefficients, the exterior coordinates and the shared
   preparation times.
2. `wall_xiang.py` applies the [local parameter bias criterion](SETTINGS.md#nine-target-layout-x)
   to all 560 new nine-target layouts. In `xiang_nine.npz`, `ids` and
   `arc_m` give the target indices and sorted nonnegative arcs in
   metres. The `omega` and `bias` arrays give each layout's largest
   contraction estimate and largest estimated bias over the error signs.
   Of the 560 layouts, 559 have `omega < 1`. The smallest `bias`
   among these occurs at zero-based row 4. `wall_network.py` reads
   `selected` and the corresponding target IDs for `X_9` before
   writing `plans.json`.
3. In `plans.json`, `trials` gives the target IDs and measurement
   settings. Compare `base` with `xy` for the effect of retaining both
   displacement components at the seven original targets. Starting
   with `xy`, the sequence `U_add2`, `U_add4`, `U_add6` adds one pair
   per step by uniform spacing, retaining all preceding positions.
   The keys `limit` and `epoch` use two additional TS60 precision
   levels at the same nine positions of `P_9`.
4. `truth.npz` stores the independent fields, target coordinates,
   shapes and standard normal draws for the first sample. In
   `validation_KEY.npz`, use `layouts` and `metrics` to index `values`
   by layout, shape, draw and metric. The fitted `q` uses the same
   first three axes. To rerun one comparison on the same reference
   data use `python code/wall_network_trial.py --reuse-truth --key TS60`.
5. For Table 4, use the TS60 rows in `estimates.csv` for the RMS error
   statistics over 3,072 trials per layout. The means in `first_mm`,
   `second_mm` and `boundary_mm` correspond to the three successive
   contour updates. For the
   precision analysis use the keys `limit`, `TS60` and `epoch`.
   `no_contour_gain` is the fraction of fits whose contour error
   equals or exceeds the starting error.
   Multiply by `targets × draws` (1536 × 2) for the count. The
   `invalid` column counts nonfinite outputs separately.
   For Figure 9, read the `components` and `count` entries of `change`
   in `paired.csv` for the contour and the two displacement fields.
   In `strata.csv` the six rows per instrument profile give the
   mean errors of `P_9` by shape class and initial contour deviation.
6. `precision.csv` gives the propagated chord and settlement errors.
   `spectra.csv` gives the local data spectrum in inverse mm and
   the scale contribution to local joint uncertainty in mm.
   Each entry in `correlations.npz` other than `gram` stacks the column
   cosines and local parameter correlations, log amplitude first.
7. `iteration_check.csv` compares polynomial and full mixed PINN
   updates for `xy`, `P_9` and `U_9`. The timing records in
   `cost.csv` and `budgets.csv` include `X_9` as well. They give
   individual serial times and errors at common time limits.
   For each layout in Table 4 take the medians of `update3_ms` and
   `total_ms` over the 12 TS60 cases. The latter includes the final
   field solution and amplitude fit. Pooling the four profiles gives
   48 timed cases per layout.

   For Figure 11 use the same 12 TS60 cases in `cost.csv` for both
   time and error. At time t count how many of `update1_ms`,
   `update2_ms` and `update3_ms` are at most t in each case. These
   are cumulative times. Read `step0_mm` for zero completed updates
   or `step1_mm` through `step3_mm` for one through three updates.
   Average those 12 errors at each completion time. The common
   budgets in `budgets.csv` give the corresponding means in
   `boundary_mm`. For the shared preparation times see
   `response.npz`. For the cost of selecting X see `selection_s`
   in `xiang_nine.npz`.
8. The support refinement results are under `../mesh/` relative to
   `network/`. The `fields`, `response` and `truth` steps check the field
   approximation, fit the polynomial on the finer frame and compute
   the refined fields at the test shapes. The `original` and `refined` steps
   fit the same readings at the nine fixed positions of P for each
   of the four instrument profiles at e = 0.10 mm. The `checks` step
   writes `derivatives.csv` and `updates.csv`. Use
   `python code/wall_mesh.py --parts summary` to rebuild `predictions.csv`.
   Match each `profile` and `metric` to the same entries in the
   original-resolution estimates for the support discretization check.

With the modules under `code/` on the Python path, recover a measurement
and the fitted spatial fields as follows. Use `dense=True` in `restore`
to evaluate additional exterior points.

```python
import numpy as np
from edzshape.wall_case import case
from wall_network_trial import measurements, restore, surveys, DRAWS

key, layout, target, draw = "TS60", "P_9", 3, 1
plan = surveys()[key][layout]
index = np.array([DRAWS*target + draw])
data, white = measurements(case()[0], plan, index)
field = restore(key, layout, target, draw)
wall_error = field["target_mm"] - field["reference_target_mm"]
heldout = wall_error[field["holdout"]]
rock_error = field["u_error_mm"]
stress_error = field["stress_error_MPa"]
```
