# Adaptive Nonlinear Reduced-Order Model

**One trained decoder on every leaf of an adaptive quadtree.** Code for the final project report (`report/main.pdf`).

A regular nonlinear-manifold reduced-order model (NM-ROM) has one decoder for the whole domain. It cannot add
resolution where the solution is sharp. This code builds a reduced-order solver that can:

- The domain is covered by the leaves of a quadtree.
- **Every leaf holds 10 numbers** `theta = (z, a, s)`: an 8-number latent `z`, an offset `a`, a scale `s`.
- The field on a leaf is `u(xi) = a + s * g(z, xi; c)`. `g` is **one network shared by all leaves and all levels**;
  `c = log2(viscosity / leaf width)` tells it the leaf size.
- Each leaf advances its 10 numbers by projecting the PDE onto the directions `g` can move in (a **10 x 10 solve per
  leaf**). Leaves talk only through face fluxes. Time stepping is explicit RK4.
- Leaves **split** where the decoder cannot follow the PDE and **merge** where one decoder is enough.

Test problem: 2D viscous Burgers, `u_t + u (u_x + u_y) = nu Lap u` on the unit square, `u = 0` on the walls,
`nu = 0.001`, to `t = 0.25`.

---

## Results in one table

Worst relative L2 error over the output times on three held-out cases with sharp features. Target: 1%.

| Method | Unknowns | Pulse | Ridge | Two pulses | Reaches 1%? | Seconds |
|---|---|---|---|---|---|---|
| Autoencoder NM-ROM | 64 | 19.3% | 24.7% | 20.5% | no | 3 |
| Autoencoder NM-ROM | 256 | 17.7% | 23.4% | 18.1% | no | 8 |
| CROM-style NM-ROM | 64 | 2.8% | 2.6% | 2.6% | no | 49 |
| CROM-style NM-ROM | 128 | 3.7% | 3.0% | 5.3% | no | 99 |
| POD + LSPG (linear) | 4,096 | 0.17% | 0.69% | 0.20% | yes | 128 |
| **This code, tol 0.05** | 677-769 | **0.72%** | **0.73%** | **0.74%** | **yes** | 2.6 |
| **This code, tol 0.02** | 785-1,063 | **0.52%** | **0.53%** | **0.54%** | **yes** | 6.8 |

- Seconds are warm solve times (compilation excluded) averaged over the three cases, for every method.
- Both rows of this code use the same deepest level (5), so only the tolerance changes between them. The number of
  unknowns changes with the case, so its range is given.
- The baselines ran on an NVIDIA A100; this code ran on a workstation with an NVIDIA GB10 GPU.
- **Not a win yet:** the adaptive-mesh code Basilisk reaches 1% on these cases with 3,514-8,186 cells in 1.1 s on
  average on one CPU core of the same workstation. This code needs 5-11 times fewer unknowns but takes 2.6 s on
  average: 2-3 times slower.

---

## What is here

| Path | What it is |
|---|---|
| `lpt/model.py` | the decoder `g` (a hypernetwork makes the first layer from `(z, c)`) and the encoders |
| `lpt/data.py`, `lpt/train.py` | cutting training solutions into leaves; autoencoder training |
| `lpt/fit.py` | putting a field onto leaves: encoder guess, then Levenberg-Marquardt |
| `lpt/solver.py` | **the method on a uniform tree, in its most readable form**: per-leaf tangent projection, fluxes, RK4 |
| `lpt/validate.py`, `lpt/checks.py` | representation and solve checks; derivative, RK4-order, integral and cost checks |
| `adaptive/decoder_only.py` | **the adaptive tree with decoder leaves only**: settings of the report and the driver |
| `adaptive/solver/atsolve.py` | the adaptive solver: leaves of different sizes, the split indicator, child and merge fits, 2:1 balance |
| `atree/tree.py` | quadtree bookkeeping: leaves, faces between leaves, 2:1 balance, split and merge |
| `bench/` | test cases, the spectral reference solver (`spectral.py`), scoring |
| `scripts/make_references.py` | makes the reference solutions (`refs/`) |
| `scripts/reproduce_report.sh` | reruns everything behind the report's tables and figures |
| `weights/model_k8.pkl` | the trained decoder behind every number (training log: `weights/train_k8.json`) |
| `results/` | the saved numbers the report was built from |
| `report/` | LaTeX source and PDF of the report; `table_numbers.py` prints the numbers of its tables from `results/` |
| `baselines/` | code of the baselines, for the record (see `baselines/README.md`) |
| `tests/` | unit tests |

Reading order for the method: `lpt/model.py` -> `lpt/fit.py` -> `lpt/solver.py` (`leaf_data` -> `outside` -> `system` ->
`rate` -> `advance`) -> `adaptive/decoder_only.py`.

---

## Install

Python 3.10+, a GPU with CUDA 12 (CPU works, about 65 times slower).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Reference solutions (needed once, for scoring)

Errors are measured against a spectral reference. Make it with the included solver (several minutes on a GPU):

```bash
.venv/bin/python scripts/make_references.py --out refs/burgers2d --dim 2
.venv/bin/python scripts/make_references.py --out refs/burgers2d_hard --dim 2 --nu 0.00025    # only for one slow test (unseen viscosity)
```

`refs/` is the default location; set `LPT_REFS=/some/folder` to use another one.

## Run

```bash
# adaptive tree, decoder leaves only: four held-out cases (about 3 minutes, mostly one-off compilation)
.venv/bin/python -m adaptive.decoder_only --cases devA,devB,devC,devD --tol 0.05 --lmax 5

# tighter tolerance, deeper tree; also save the solution and the tree
.venv/bin/python -m adaptive.decoder_only --cases devC --tol 0.02 --lmax 5 --fields 1

# uniform tree, the short readable solver
.venv/bin/python -m lpt.validate solve all
.venv/bin/python -m lpt.validate represent all --level 3        # best possible fit, no solve
```

`--tol` is the split tolerance on the projection residual; `--lmax` the deepest level (leaf width `2^-lmax`).
Cases: `devA` smooth (control), `devB` pulse, `devC` ridge, `devD` two pulses. The decoder never saw them.

Expected output of the first command:

```
devA_smooth      worst error 0.29%   unknowns 640   leaves up to 64   steps 81    ...
devB_pulse       worst error 0.72%   unknowns 677   leaves up to 73   steps 114   ...
devC_ridge       worst error 0.73%   unknowns 769   leaves up to 79   steps 182   ...
devD_two_pulses  worst error 0.74%   unknowns 693   leaves up to 79   steps 139   ...
```

## Reproduce the solver results and figures

```bash
bash scripts/reproduce_report.sh          # about 45 minutes on one GPU; writes results/ and report/figures/
.venv/bin/python report/table_numbers.py  # prints the numbers of the report's tables from results/
cd report && latexmk -pdf main.tex
```

The reproduction script reruns the adaptive and uniform solver experiments, verification checks, and figures. report/table_numbers.py prints table values from saved results. The global-ROM and Basilisk baselines are stored but are not rerun. Training data is not included.

## Tests

```bash
.venv/bin/python -m pytest -m "not slow"     # unit tests, about 2 minutes
.venv/bin/python -m pytest -m slow           # full solves, about 10 minutes (needs refs/)
```

| File | Checks |
|---|---|
| `test_model.py` | weights load; the leaf-size input spans the trained levels; point decoder = batched decoder; encoders; normalization |
| `test_solver.py` | Jacobian, gradient and Laplacian of the decoder against finite differences; zero stays zero; integral conserved |
| `test_train.py` | training runs and lowers the validation loss on a tiny synthetic set |
| `test_adaptive.py` (slow) | the adaptive tree stays decoder-only, keeps the integral, splits and merges, and reproduces the report's errors |
| `test_cases.py` (slow) | every case solved and fitted on a uniform tree |

Measured checks (`results/checks/`): Jacobian against finite differences 1.6e-10, gradient 3.7e-7, Laplacian 3.9e-7;
RK4 observed orders 4.05, 4.03, 4.00; integral of `u` within 2.1e-4 of the reference over a whole solve; cost
168-190 microseconds per leaf per RK4 step from 64 to 4,096 leaves.

## Training (cannot be rerun from this repository)

```bash
.venv/bin/python -m lpt.data data/                 # needs the 504 solved training cases (LPT_TRAIN), about 12 GB
.venv/bin/python -m lpt.train data/ 8 40000        # -> weights/model_k8.pkl, about 30 minutes on one GPU
```

The 504 training solutions are too large for the repository. The trained weights are included, so every solver
result can be rerun without training.

---

## What is honest to say

- **Fewer unknowns, not less time.** Each unknown is advanced through a neural network (320 network points per leaf,
  four times per step). That costs more than the unknowns it saves.
- **Decoder leaves only, by settings.** `adaptive/solver/atsolve.py` is the research solver of the study. It can also
  carry a second, polynomial kind of leaf. The report does not use it: `adaptive/decoder_only.py` switches it off
  (`tol_up=0`, `tol_dn=-1`, `lmin=3`) and asserts after every run that every leaf was a decoder leaf at all times.
  The small tables in `atree/dg.py` are only used inside that solver.
- **Trained range.** Leaves are limited to widths 1/8 to 1/64 at viscosity 0.001, the range the decoder was trained on.
- **A coarse uniform tree drifts on the ridge case** (2.6% error or more at leaf width 1/8). The adaptive tree avoids
  this because leaves with a poor initial fit are split.
- **Tuning.** The tolerance was chosen on the same four cases that are reported. The decoder never saw them, but
  the settings did.
- **Baselines.** The NM-ROM and POD baselines are our own implementations without hyper-reduction; their code is
  included for the record but does not run from this repository (`baselines/README.md`).

## Libraries

[JAX](https://github.com/jax-ml/jax) (solver, automatic differentiation, GPU), [Optax](https://github.com/google-deepmind/optax)
(training), NumPy, Matplotlib (figures), pytest. Baseline: [Basilisk](http://basilisk.fr).

## Use of AI tools

AI assistants (Anthropic's Claude through Claude Code, and OpenAI Codex for reviews) were used extensively to write
and refactor this code, run experiments, and draft the report. See the statement at the end of the report.
