# Tunnel cavity reconstruction from support displacements

This repository includes the 84 survey measurements, support geometry, model
inputs and Python programs for the tunnel study. It also includes a separate
free-cavity example. Run the commands from the folder containing this file,
`code/` and `results/`.

## Installation

The calculations use the CPU. In a Python 3.13 environment (tested with
3.13.7), install the four dependencies with

```text
python -m pip install -r requirements.txt
```

## Inspect the measurements and Table 5

```text
python code/wall_windows.py
python code/reproduce_pinn.py table5
```

The first command reads [the survey records](results/shaft_inputs/field_measurements.csv)
and writes the four displacement increments between days 16 and 30 to
`results/wall/windows.json`. The second prints the 36 paired percentage
reductions and their 95% intervals from [the supplied comparisons](results/wall/holdout/paired.csv).

## Repeat the calculations

| Task | Command |
| --- | --- |
| Select the nine targets of layout P from 560 candidate layouts using the supplied calibration | `python code/reproduce_pinn.py placement` |
| Refit the model, select the layouts and repeat both survey samples, including the comparisons in Tables 4 and 5 | `python code/reproduce_pinn.py all` |
| Repeat the free-cavity trials | `python code/reproduce_pinn.py cavity` |

The full run uses multiple CPU processes and writes new results under
`results/`. Run it in a separate copy to preserve the supplied files.
[Reproduction instructions](code/REPRODUCING.md) describe the individual
steps, tests and output files. [Numerical settings](code/SETTINGS.md)
give the measurement conventions, random seeds and model parameters.
