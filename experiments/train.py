"""Run the matched 64-block experiments. Each task produces one atomic CSV."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import matched_data as samples
from .ridge import VAR, pcg, solve

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "experiments/attention/protocol.json").read_text())
BUDGETS = sorted(map(int, PROTOCOL["steps"]))
BASE = ["standalone", "fixed90", "random_pair", "random_trio"]
CASES = BASE + list(samples.CONDITIONS)


def fit_ridge(x, y, test, target, budgets, audit=False):
    """Update the data sufficient statistics; solve afresh for each budget."""
    gram = np.zeros((129, 129))
    rhs = np.zeros(129)
    x, test = x.reshape(-1, 128), test.reshape(-1, 128)
    start = 0
    for n in budgets:
        block, response = x[start:n], y[start:n]
        gram[:-1, :-1] += block.T @ block
        gram[:-1, -1] += block.sum(axis=0)
        gram[-1, :-1] = gram[:-1, -1]
        gram[-1, -1] = n
        rhs[:-1] += block.T @ response
        rhs[-1] += response.sum()
        regularized = gram + np.diag(np.r_[1 / VAR, 0.0])
        w, _, residual = pcg(regularized, rhs)
        if audit:
            np.testing.assert_allclose(w, solve(regularized, rhs, assume_a="pos"),
                                       atol=1e-8, rtol=1e-8)
        yield n, np.mean((test @ w[:-1] + w[-1] - target) ** 2), residual
        start = n


def fit_attention(x, y, test, target, budgets, task):
    from . import transformer as net
    for n in budgets:
        steps = PROTOCOL["steps"][str(n)]
        _, _, ema = net.trajectory(x, y, task, n, [steps])
        pred = net.predict(test, net.projected(ema[0]))
        np.testing.assert_allclose(pred[:2], net.forward_literal(test[:2], ema[0]), atol=1e-9)
        yield n, np.mean((pred - target) ** 2), steps


def run(job):
    model, task, smoke = job
    folder = ROOT / "results" / ("smoke" if smoke else "runs") / model
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{task}.csv"
    if path.exists() and not smoke:
        return path
    budgets = BUDGETS[:1] if smoke else BUDGETS
    theta, z, eps, test, target = samples.data(task, budgets[-1])
    designs = dict(zip(BASE, samples.angles(task)))
    designs.update({k: [0.0, phi] for k, phi in samples.condition_angles(task).items()})
    rows = []
    for case, angles in designs.items():
        assert all(n % len(angles) == 0 for n in budgets)
        x, y = samples.get_xy(z, eps, theta, angles)
        if model == "ridge":
            fits = fit_ridge(x, y, test, target, budgets, audit=smoke)
        else:
            fits = fit_attention(x, y, test, target, budgets, task)
        for n, mse, diagnostic in fits:
            rows.append((task, case, n, mse, diagnostic))
    metric = "relative_gradient" if model == "ridge" else "steps"
    df = pd.DataFrame(rows, columns=["task", "condition", "n", "mse", metric])
    assert np.isfinite(df.mse).all()
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["ridge", "transformer"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="Fit all eight designs at n=60 on task 1000.")
    args = parser.parse_args()
    tasks = PROTOCOL["confirmation_ids"]
    if args.model == "transformer":
        from . import transformer
        transformer.check()
    else:
        tasks = tasks + list(range(7000, 7048))
    if args.smoke:
        tasks = tasks[:1]
    jobs = [(args.model, task, args.smoke) for task in tasks]
    with ProcessPoolExecutor(args.workers) as pool:
        for path in pool.map(run, jobs):
            print(path.relative_to(ROOT), flush=True)
    if args.smoke and (ROOT / "data" / f"{args.model}.csv.gz").exists():
        df = pd.read_csv(path)
        ref = pd.read_csv(ROOT / "data" / f"{args.model}.csv.gz")
        paired = df.merge(ref, on=["task", "condition", "n"], validate="1:1")
        assert len(paired) == 8
        print("Max absolute MSE difference:", abs(paired.mse_x - paired.mse_y).max())
        np.testing.assert_allclose(paired.mse_x, paired.mse_y, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    main()
