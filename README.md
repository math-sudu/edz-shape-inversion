# Shape-response PINN cavity inversion

Code for **Shape-response physics-informed neural networks for equivalent-cavity
inversion from sparse tunnel displacements**, by Pengcheng Zhu and Tielin Chen.

The method fits a mixed displacement/stress PINN at each trial geometry,
solves seven differentiated physics problems for its shape response, and
updates the shape with a bounded, amplitude-profiled least-squares objective.
The package also includes the joint inverse-PINN comparison.

## Install and check

Use Python 3.13 and run these commands from the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python code/run.py check
```

The check reloads the initial physical field and all seven response networks,
compares the 12 readings and their Jacobian with the original saved arrays,
checks amplitude-profile derivatives, and exercises the numerical optimizer.
The implementation uses CPU float64 and four threads. SciPy 1.16.2 is pinned
because the joint optimizer uses its restartable L-BFGS-B workspace.

## Run the inversions

```bash
# Baseline four-channel inversion, followed by both eight-channel continuations.
python code/run.py invert --out results/noiseless

# Same three layouts, using the paper's shared 36-channel noise realization.
python code/run.py invert --noise --out results/paired-noise

# Joint inverse PINN, starting from the same fitted noiseless baseline.
python code/run.py joint --baseline results/noiseless/baseline_4/endpoint.pt --out results/joint
```

Both eight-channel continuations start independently from the fitted baseline.
All seven shape coordinates remain free; the reference amplitude and bounds
come from the supplied settings. The commands retain the paper's physical
losses, field/response optimizers and shape trust-region solve. Full inversions
can take many CPU hours. Each output directory must be new and inside this
repository. Results include fitted states, trajectories and endpoint boundary
and unused-channel errors. Intermediate neural states are generated during a
run; they are not distributed in this repository.

The initial checkpoint contains the original pretrained physical field and
seven response networks at q = 0. It is the common input to these inversions,
not a recovered endpoint. This compact release starts from that checkpoint;
pretraining history, paper artwork and the complete figure-reproduction archive
are omitted. Final checkpoints and exact manuscript data are also supplied
with the paper's supplementary data.

## Files

- `code/edzshape/`: mixed-field PINN, geometry differentiation, fixed observation
  operators, response equations, amplitude profiling, local information and
  joint inverse-PINN implementation.
- `code/run_pinn_inverse_e2.py`: the original `InversePath` implementation;
  `run_pinn_response_f2_execution.py` contains its original physical optimizer.
- `code/run.py`: portable loading, execution and endpoint evaluation.
- `inputs/geometry.json`: reference Laurent map and section dimensions in metres.
- `inputs/settings.json`: network, physics, coordinate bounds and optimizer settings.
- `inputs/{baseline_4,information_8,uniform_8}.json`: exact fixed instruments,
  selected observations in millimetres and covariance in square millimetres.
- `inputs/initial_state.pt`, `collocation.npz`, `readers.json`: shared initial
  neural state, physical collocation points and the 12-channel union ordering.
- `inputs/layout_selection.json`: the 33 prior geometries, selection scales and
  fixed layout definitions. Channel indices are zero-based in the 36-channel pool.
- `inputs/paired_noise.json`: the shared noise draw used by `--noise`.
- `inputs/reference_readings.json`: compact original arrays used by `check`.
- `inputs/evaluation.json`: synthetic target and the 24 common unused channels;
  these enter only the post-fit endpoint evaluation.

Shape coordinates are ordered as Re(c1), Im(c2), Re(c3), Im(c1), Re(c2), Im(c3),
log(R/R0), with physical increments equal to `coordinate_bounds * q`.
All distributed numerical routines are taken from the manuscript source;
batch-specific preparation, audit and plotting code is excluded.
