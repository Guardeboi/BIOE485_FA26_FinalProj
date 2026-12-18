# BIOE 485 Final Project: sparse-array ultrasound reconstruction

Team Members: Rohit Datta, Migul Jain

Regularized least-squares reconstruction from sparse ultrasound array data,
solved with gradient descent, Nesterov acceleration and L-BFGS.

## Contents

| Path | What it is |
|---|---|
| `BIOE485_Final_Report.pdf` | The final report: 7-page two-column conference paper (IEEE conference format) |
| `BIOE485_Final_Report.tex` | LaTeX source of the report (IEEEtran class; uses `figures/`). Compile with `tectonic BIOE485_Final_Report.tex` or `pdflatex` (twice) |
| `code/forward.py` | Time-of-flight operator A, channel selection P, objective, gradient, Lipschitz estimate |
| `code/optim.py` | Gradient descent, Nesterov (FISTA schedule, gradient restart), L-BFGS (two-loop, exact line search), CG reference, Lanczos estimate of kappa |
| `code/metrics.py` | PSNR, SSIM, CNR, B-mode formation, relative error |
| `code/usdata.py`, `code/setup_problem.py` | zea/HDF5 loading, demodulation to IQ, grid and problem set-up, noise model |
| `code/validate.py` | Adjoint test, gradient check, agreement with the CG solution (Table 3 of the report) |
| `code/run_experiments.py` | All experiments: stages `sparsity`, `reg`, `noise`, `pattern`, `sim`, `points` |
| `code/make_figures.py` | Figures of the report from the stored results |
| `results/*.json` | Stored outputs of every stage (the numbers in the report's tables) and run logs |
| `figures/` | Figures produced by `make_figures.py` (the report uses `fig_convergence`, `fig_images`, `fig_sim`) |

## Reproducing

Data: Open-H-RF (CC BY 4.0), https://huggingface.co/datasets/nvidia/Open-H-RF. Download these two files and put
them in a folder `data/` next to `code/` (the scripts locate it relative to their own position):

- `JHU_Alpinion_L3-8_CPWC_hypoechoic.hdf5` (cyst phantom, all main experiments)
- `L7_CPWC_193328.hdf5` (wire phantom, `points` stage)

```
pip install -r code/requirements.txt
cd code
python validate.py                  # about 1 min and 2 GB of RAM, writes ../results/validation.json
python run_experiments.py sparsity  # about 10 min; other stages: reg noise pattern sim points
python run_experiments.py           # all stages, about 45 min on a laptop CPU (larger problem than validate.py: allow several GB of RAM)
python make_figures.py              # needs the .npz files written by run_experiments.py
```

The `.npz` files (images and iterates, about 100 MB) are not included; `run_experiments.py` regenerates them,
and `make_figures.py` reads them. The `.json` files in `results/` contain every number quoted in the report.

Results were generated with Python 3.9, numpy 2.0.2, scipy 1.13.1, matplotlib 3.9.4, scikit-image 0.24.0.
Random choices use fixed seeds (channel patterns 0, 1, 2; noise stage 7; simulation noise 11; see `run_experiments.py`).
Re-running `validate.py` under Python 3.12 / numpy 2.5 / scipy 1.18 reproduced Table 3 up to rounding-level differences
(e.g. adjoint mismatch 7.9e-15 instead of 6.4e-15; NAG distance to CG 4.6e-8 in both).
