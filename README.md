# Shape-response PINN for equivalent tunnel cavities

This package contains the code, synthetic observations, fixed instrument
coordinates and trained networks for the cavity reconstruction experiments.
The full solver trains a mixed elastic field at each trial geometry and
updates its seven response networks after accepted steps. The repeated
experiments use a quadratic approximation in their hidden features and
retain the nonlinear coordinate transformation at fixed instruments.

## Installation and replay

Run the commands from the package root in a Python 3.13 environment.
The computations use double precision on CPU.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python code/run.py check
python code/run.py replay --out results
```

`check` verifies the synthetic observations, shared noise draw, field and
response gradients, amplitude profile and numerical optimizer.
`replay` starts a fresh output directory, copies the numerical inputs in
`inputs/evidence` and evaluates both the noiseless and noisy full-solver
endpoints without training. It also computes the following results.

- `results/ensemble/noise_summary.csv`, `start_summary.csv` and
  `layout_summary.csv` reproduce the statistics for Table 4, the
  initialization study and Figure 11 from the supplied per-fit results.
  These records include the original timings. Source observations in
  `observations_mm.csv` are ordered by target, beginning with the
  original target in row 1, with columns in the order of `channels.csv`.
- `results/design/path.csv` and `statistics.json` give the local spectra,
  parameter correlations, null-space errors and matched-budget comparisons
  from the accepted states. Times refer to the original runs.
- `results/verification/validation.json` compares displacement, stress,
  wall traction, observation derivatives and weakest modes with independent
  complex potentials. `derivatives_mm_per_q.csv` separates material and
  transport terms for each channel and shape coordinate.
- `training.csv` compares initial fields trained from three seeds at equal
  iteration counts. `refinement.csv` reports six fixed-geometry field
  refinements. The last two files are also under `results/verification`.

The following commands use `results` as the working directory for the
numerical data. To repeat the replay, choose a new directory under
`results/` and change subsequent paths accordingly.

## Channel selection and repeated inversions

The replay includes the selected layouts. To regenerate them, the first
command uses the independent prior for repeated experiments. With the
second seed, `E_8` reproduces the full-solver `information_8` layout.

```bash
python code/validate_design.py --inputs inputs/data --output results/design
python code/validate_design.py --inputs inputs/data --output results/original_design --prior-seed 2026090811
```

To run all repeated inversions and independent checks again, execute
the following sequence. This replaces the working copies of the fits
and timings under `results/ensemble`. The originals in `inputs/evidence`
remain available. The recorded timings used 18 workers for the inversions,
with one numerical thread per worker. Adjust the number of workers for
the available CPU and memory.

```bash
python code/ensemble.py --inputs inputs/data --evidence results --workers 4
python code/check_ensemble.py --inputs inputs/data --evidence results --workers 4
python code/summarize_ensemble.py --evidence results
```

The channel order in `inputs/data/channels.csv` is zero-based. Positions
are in metres. A reading projects the observation displacement minus the
reference displacement onto the listed unit direction, then converts
metres to millimetres. A blank reference denotes zero motion at infinity.
`geometry_coefficients.csv` gives all 17 complex coefficients. The order
of the seven coordinates and their scale factors are in `parameters.json`.
Each fit uses the principal submatrix of `covariance_mm2.csv` in layout
order. The common 24 unused channels apply to the three original layouts.
An additional 32 channels shifted by half a sector allow comparisons
across the expanded layout set.

The prior, random layouts, test geometries, noise draws and starting
points use seeds 2026122001 through 2026122005, respectively. One
36-component noise draw is shared across layouts and noise levels for a
given geometry and replicate. The output under `results/ensemble` covers
paired noise levels (`paired.csv`), multiple starts (`starts.csv`), elastic
parameters, support pressure and finite anchorage (`sensitivity.csv`).
`forward.csv` checks fitted states with the full elastic solution.
`reference.csv` records independent inversions using this solution.

## Full field and response updates

Each `prepare` command loads the supplied initial field and seven response
networks. `invert` fits the four-channel baseline and uses that state to
start each eight-channel continuation. Use a new directory for each run.
These solves require many CPU hours.

```bash
python code/run.py prepare --out results/preparation
python code/run.py invert --prepared results/preparation --restart-uniform --out results/noiseless
python code/run.py prepare --noise --out results/noisy_preparation
python code/run.py invert --prepared results/noisy_preparation --out results/noisy_fit
```

In the noise-free uniform run, the fourth response at accepted step 6
was resumed from its 6000-iteration checkpoint. `--restart-uniform`
resets the L-BFGS history there and restarts the trust-region solver
after the seven responses are complete. Omit the option for an
uninterrupted solve. The archived cost includes 500 further iterations
before the interruption. Repetition starts from the retained weights
and skips those discarded iterations.

The noisy case uses a standard normal vector from NumPy PCG64 with seed
entropy `[20260919, 0]`, multiplied by the Cholesky factor of the full
covariance. After fitting all three layouts, the program reads
`evaluation.json` to compute boundary and prediction errors against the
noise-free targets.

To compare accepted states and computational costs from a fresh
noise-free run, pass the output directory for both trajectory arguments.

```bash
python code/validate_path.py --inputs inputs/data --output results/new_path --extract results/noiseless results/noiseless
```

## Training from the beginning

```bash
python code/verify_training.py --data inputs/data --geometry inputs/geometry.json --out results/initial --initial
python code/run.py prepare --field results/initial/initial_field.pt --out results/new_preparation
python code/run.py invert --prepared results/new_preparation --restart-uniform --out results/new_fit
```

The first command fits three independent fields with seeds 20260907,
20260908 and 20260909 on common nodes (seed 20260907). The first field
receives one additional 4000-iteration refinement. The second command
trains seven responses from that field, using seed 20262910 and nodes
with seed 20260910. For the noisy case add `--noise` to `prepare` and
omit `--restart-uniform` from `invert`.
Initial fields and subsequent inverse solves use four CPU threads.
The initial fields used the PyTorch 2.8.0 cu126 build on CPU. Responses
and full inversions used the CPU build. Numerical libraries and hardware
can affect optimizer trajectories and elapsed times.

To repeat the doubled-node field fits at the saved terminal geometries,
use the following commands. Each of the three paired seeds 20261221
through 20261223 uses one CPU thread per fit. Independent field and
traction checks use seed 20261220.

```bash
python code/verify_training.py --data inputs/data --geometry inputs/geometry.json --out results/new_fields --workers 6
python code/verify_responses.py --data inputs/data --geometry inputs/geometry.json --weights inputs/evidence/verification/checkpoints.pt --refits results/new_fields --out results/new_comparison
```
