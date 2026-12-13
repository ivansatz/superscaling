"""Replay the compact-prior Gaussian experiment on the frozen orientation design."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import gaussian, prefix
from .designs import bayes_grid, UNIFORM

ROOT = Path(__file__).resolve().parents[1]


def replay(job):
    group, dest = job
    first = group.iloc[0]
    path = dest / (first.grid + "_" + first.file + ".csv")
    if path.exists() and "smoke" not in dest.parts:
        saved = pd.read_csv(path)
        if np.array_equal(saved.n, group.n):
            return path
    angles = json.loads(first.angles)
    ratio = [1] * len(angles)
    if first.grid == "prefix":
        # The same 3,960 rows underlie every small-budget prefix of a run.
        x, y, w = prefix.sample_data(angles, ratio, first.seed, n=3960, J=64)
    rows = []
    for r in group.itertuples():
        if r.grid == "prefix":
            blocks = 64
            for power in range(10, 16):
                fit = prefix.integrate(x[:r.n], y[:r.n], w, r.integration_seed, power=power)
                if (fit["integration_se"] <= .02 * fit["risk"] and fit["min_ess"] >= 100
                        and fit["max_weight"] <= .10):
                    break
            draws = 2**power
        else:
            blocks, _ = gaussian.choose_J(r.n, angles, ratio)
            stat = gaussian.data_statistics(r.n, blocks, angles, ratio, r.seed)
            uniform = r.condition in UNIFORM
            fit = gaussian.integrate(stat, r.integration_seed,
                                     draws=512 if uniform and r.n <= 6000 else 128,
                                     max_draws=131072 if uniform else 262144)
            draws = fit["draws"]
        if not (fit["integration_se"] <= (.02 if r.grid == "prefix" else .01) * fit["risk"]
                and fit["min_ess"] >= 100 and fit["max_weight"] <= (.1 if r.grid == "prefix" else .05)):
            raise RuntimeError(f"Posterior precision target missed: {r.file}, n={r.n}")
        rows.append((r.grid, r.file, r.condition, r.n, r.batch, r.weight, fit["risk"],
                     fit["integration_se"], fit["min_ess"], fit["max_weight"], blocks, draws, r.angles, r.seed, r.integration_seed))
    result = pd.DataFrame(rows, columns=["grid", "file", "condition", "n", "batch", "weight",
                                         "risk", "integration_se", "min_ess", "max_weight", "J", "draws", "angles", "seed", "integration_seed"])
    tmp = path.with_suffix(".tmp")
    result.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


def summarize(df):
    groups = ["grid", "condition", "n", "batch"]
    batches = df.assign(weighted=df.weight * df.risk).groupby(groups)[["weight", "weighted"]].sum()
    np.testing.assert_allclose(batches.weight, 1.0, atol=1e-12, rtol=0)
    stats = batches.groupby(["condition", "n"]).weighted.agg(
        mean_risk="mean", standard_error="sem", independent_units="size")
    return stats.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="Replay one dataset per design and grid.")
    args = parser.parse_args()
    df = bayes_grid()
    dest = ROOT / "results" / ("smoke" if args.smoke else "runs") / "bayes"
    dest.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        df = df.groupby(["grid", "condition"]).head(1)
    jobs = [(group, dest) for _, group in df.groupby(["grid", "file"])]
    with ProcessPoolExecutor(args.workers) as pool:
        files = list(pool.map(replay, jobs))
    rerun = pd.concat([pd.read_csv(path, float_precision="round_trip") for path in files])
    assert len(rerun) == len(df)
    print(len(rerun), "datasets; minimum ESS:", rerun.min_ess.min())
    ref = ROOT / "data/bayes.csv.gz"
    if ref.exists():
        archived = pd.read_csv(ref, float_precision="round_trip")
        both = rerun.merge(archived, on=["grid","condition","seed","n"], validate="1:1")
        assert len(both) == len(df)
        print("Largest relative risk difference:", abs(both.risk_x/both.risk_y - 1).max())
        if args.smoke:
            np.testing.assert_allclose(both.risk_x, both.risk_y, rtol=1e-6, atol=1e-12)
    if not args.smoke:
        summarize(rerun).to_csv(dest.parent / "bayes.csv", index=False)


if __name__ == "__main__":
    main()
