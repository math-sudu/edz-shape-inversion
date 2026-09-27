# Shape-response PINN cavity inversion

Code for **Physics-informed reconstruction and identifiability of equivalent
tunnel cavities from sparse displacements**, by Pengcheng Zhu and Tielin Chen.

The implementation trains a mixed displacement/stress PINN and seven shape
response networks, profiles out the unknown displacement amplitude, and
reconstructs an equivalent tunnel cavity using fixed physical instruments.

## Installation

Use Python 3.13 in a virtual environment, then install the dependencies:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python code/run.py check
```

The checks exercise synthetic observation generation, field and response
gradients, amplitude profiling and the numerical optimizer.

## Reproduction

Run these commands from the repository root:

```bash
python code/run.py prepare --out results/preparation
python code/run.py invert --prepared results/preparation --out results/noiseless
```

Preparation generates the noiseless observations and collocation points, then
trains the reference field and all seven shape responses from random
initialization. Inversion fits the four-channel baseline and starts the
information and uniform eight-channel continuations from that shared baseline.

The baseline information analysis reports boundary-normalized shape directions
and sensitivities. Each endpoint includes boundary RMS error and displacement
prediction RMS error at the same 24 unused channels.

Training uses CPU float64 with four threads and the physical objectives and
optimizer settings in `inputs/settings.json`. Full preparation and inversion
take many CPU hours. Outputs must use a new directory under `results/`.

## Repository contents

- `code/run.py`: input generation, training, inversion and endpoint evaluation.
- `code/edzshape/`: geometry, elasticity, neural fields, differentiated physics,
  fixed observation operators and local shape information.
- `code/run_pinn_inverse_e2.py`: the field/response/shape update procedure.
- `code/run_pinn_response_f2*.py`: serialization and numerical optimization.
- `inputs/geometry.json`: the reference cavity map.
- `inputs/settings.json`: physical and numerical parameters, fixed instruments,
  three layouts and the synthetic target.

Weights, sampled arrays, observations, trajectories and computed results are
generated locally under `results/` and excluded from Git.

Shape coordinates are ordered as Re(c1), Im(c2), Re(c3), Im(c1), Re(c2), Im(c3),
log(R/R0), with physical increments given by `coordinate_bounds * q`.
