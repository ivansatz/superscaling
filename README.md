# When Does Data Mixing Superscale?

CPU experiments for studying how data source complementarity affects Gaussian Bayes risk, worst-task prediction, prior-weighted ridge regression, and a single-head Transformer. The simulations generate synthetic tasks and observations locally.

## Quick start

Use Linux with Python 3.12, GNU Make, and a C++17 compiler. No GPU or pretrained checkpoint is required. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make smoke
```

The smoke test compiles the CPU attention kernel, runs one dataset per Bayes design and grid, checks the cutoff calculation for each gap design, and fits both models on all eight source designs at the smallest budget. It checks the ridge solver against a direct solve, and attention predictions and directional derivatives against a literal forward pass. Outputs go to `results/smoke/`. This is a functional check, not a full replication.

## Run the experiments from scratch

```bash
make full WORKERS=1
```

This is a substantial computation. The Transformer alone requires 48 tasks × 42 budgets × 8 source designs. Start with one worker; increasing `WORKERS` multiplies the peak memory required for several stages. The Makefile limits BLAS and OpenMP to one thread per worker. Do not use parallel Make to launch the entire suite.

To run one part at a time:

| Command | Experiment | Main implementation |
| --- | --- | --- |
| `make bayes` | Fixed angles, uniform random pairs and trios, and power-law mass near alignment | [Designs](experiments/designs.py), [posterior integration](experiments/bayes.py) |
| `make minimax` | Mild, critical, and severe information gaps | [Cutoff search and sampling](experiments/minimax.py) |
| `make ridge` | Matched tasks and an independent replication, with 64 blocks | [Training](experiments/train.py), [ridge solver](experiments/ridge.py) |
| `make wide` | Fixed five-degree pair with growing block count | [Sufficient-statistic regression](experiments/wide.py) |
| `make transformer` | Single-head attention trained with AdamW and averaged weights | [Model](experiments/transformer.py), [C++ kernels and training schedule](experiments/attention/) |
| `make analyze` | After all five runs, compute estimates and draw the ten vector PDFs | [Analysis](experiments/analyze.py), [plots](plots/) |

The full command runs these stages in order. Bayes, ridge, wide-budget and Transformer runs reuse completed local records. Move `results/` aside before changing seeds or hyperparameters. Results are written under `results/`; PDFs are written under `figures/`.

## Replot from the optional measurement bundle

The Git repository contains code and configuration only. If you have `superscaling-experiment-data.zip`, extract it at the repository root so the five compressed CSVs sit directly under `data/`. Keep the CSVs compressed. This route requires the Python dependencies but does not compile or retrain the models.

```bash
unzip superscaling-experiment-data.zip
make figures
make verify
```

- `make figures` reconstructs the curves, confidence intervals, fitted exponents and paired Transformer comparisons, then writes the PDFs. It reads `bayes.csv.gz`, `risk.csv.gz`, `ridge.csv.gz`, `wide.csv.gz` and `transformer.csv.gz` from `data/`.
- `make verify` checks the probability weights, batch counts, Bayes means, block truncation bounds and analytic worst-task risks. The numerical audit is in [verify.py](experiments/verify.py).
- Both analysis routes write `results/risk.csv`, `results/curves.csv`, `results/exponents.csv` and `results/transformer_differences.csv`. Copy these files elsewhere before switching routes if you want to compare them.

## Numerical conventions

The Bayes simulation uses the compact task prior. Small budgets reuse nested samples and scrambled Sobol proposals. Larger budgets use exact Gaussian sufficient statistics and adaptive importance sampling. The budget counts total samples across all sources. For random orientations, each independent replicate is a probability-weighted batch, not a single stratum.

The worst-task experiment minimizes the analytic maximum risk of the cutoff estimator, then simulates training at a maximizing task. Its risk is an estimator risk, not the exact minimax value. Mild-gap and standalone reruns use fixed replacement random streams because the original simulation seeds for those curves were not available. Use the measurement bundle to reproduce the archived Monte Carlo points. Floating-point differences across CPUs and compilers may also affect training.

The matched model experiments share teachers, Gaussian draws, source angles and test sets. The Transformer uses the frozen [update schedule](experiments/attention/protocol.json); the pilot search is not repeated. The MSE target is the noiseless teacher. The uncertainty calculation resamples paired tasks within orientation strata and uses 10,000 bootstrap draws. The growing-block experiment uses a separate unstratified task bootstrap.

The fitted exponent is the negative slope of log risk against log sample budget, after removing any predicted logarithmic factor. The Gaussian and growing-block fits use budgets from 10^9 to 10^12; the matched ridge comparison uses 6,336 to 63,360. The figures show unadjusted risks.
