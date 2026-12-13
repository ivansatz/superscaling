"""Generate the numerical tables from either archived runs or new simulations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .bayes import summarize
from .train import CASES, BUDGETS
from .designs import GAPS

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results"
RUNS = OUT / "runs"
BAYES = {"Standalone": "standalone", "Fixed 5": "fixed5", "Fixed 90": "fixed90",
         "Uniform 2": "random_pair", "Uniform 3": "random_trio", "Alpha 0.1": "tail_low",
         "Alpha 0.75": "tail_critical", "Alpha 1.5": "tail_high"}
PANELS = {1: ["Standalone", "Fixed 5", "Fixed 90"],
          2: ["Standalone", "Fixed 90", "Uniform 2", "Uniform 3"],
          3: list(BAYES)[-3:], **GAPS}


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def gaussian_tables(fresh):
    if fresh:
        bayes = read(RUNS / "bayes.csv")
        gaps = read(RUNS / "minimax.csv")
        frames = []
        for panel, cases in PANELS.items():
            table = bayes if panel <= 3 else gaps[gaps.panel == panel]
            for series, case in enumerate(cases):
                frames.append(table[table.condition == case].assign(panel=panel, series=series))
        risk = pd.concat(frames, ignore_index=True)
    else:
        risk = read(DATA / "risk.csv.gz")
        # Rebuild Bayes means using independent batch units, not individual strata.
        batch = summarize(read(DATA / "bayes.csv.gz"))
        both = risk[risk.panel <= 3].merge(batch, on=["condition", "n"], validate="m:1")
        assert len(both) == 1380
        for key in ["mean_risk", "standard_error"]:
            np.testing.assert_allclose(both[key+"_x"], both[key+"_y"], rtol=1e-8, atol=1e-17)
    assert len(risk) == 7352 and not risk.duplicated(["panel", "series", "n"]).any()
    half = t.ppf(.975, risk.independent_units-1) * risk.standard_error
    risk["ci95_relative_halfwidth_pct"] = 100*half/risk.mean_risk
    risk.to_csv(OUT / "risk.csv", index=False)
    return risk


def bootstrap(seed, stratified=True):
    rng = np.random.default_rng(seed)
    weights = np.zeros((10000, 48))
    num = 8 if stratified else 1
    for j in range(num):
        ids = np.arange(j, 48, num)
        weights[:, ids] = rng.multinomial(len(ids), np.ones(len(ids))/len(ids),
                                          size=len(weights))/48
    return weights


def slope(n, y, h=0):
    x = np.log(n)
    dx = x - x.mean()
    return (np.log(y) - h*np.log(x)) @ (dx/(dx@dx))


def fit(rows, name, case, n, y, samples=None, start=10**9, stop=10**12, h=0):
    mask = (n >= start) & (n <= stop)
    assert mask.sum() >= 2
    value = -slope(n[mask], y[mask], h)
    lo, hi = (np.nan, np.nan) if samples is None else np.quantile(
        -slope(n[mask], samples[:, mask], h), [.025, .975])
    rows.append((name, case, start, stop, h, mask.sum(), value, lo, hi))


def measurements(name, fresh):
    if not fresh:
        return read(DATA / f"{name}.csv.gz")
    if name == "wide":
        rows = []
        for task in range(48):
            with np.load(OUT / "wide_records" / f"{task}.npz") as f:
                rows.extend((task, *row[:4]) for row in f["rows"])
        return pd.DataFrame(rows, columns=["task", "n", "base_blocks", "fit_blocks", "risk"])
    return pd.concat([read(p) for p in sorted((RUNS / name).glob("*.csv"))], ignore_index=True)


def model_tables(fresh, fits):
    curves, differences = [], []
    for model in ["ridge", "transformer", "wide"]:
        data = measurements(model, fresh)
        if model == "wide":
            data = data[data.base_blocks == data.fit_blocks].assign(condition="fixed5", mse=data.risk)
        arms = (("ridge", 1000, 183363), ("replication", 7000, 183364)) if model == "ridge" else (
            [(model, 1000, 626312)] if model == "transformer" else [(model, 0, 814971)])
        for label, start, seed in arms:
            W = bootstrap(seed, model != "wide")
            last = {}
            for case in (CASES if model != "wide" else ["fixed5"]):
                df = data[data.condition == case].pivot(index="task", columns="n", values="mse")
                df = df.loc[range(start, start+48)].sort_index(axis=1)
                n, values = df.columns.to_numpy(dtype=int), df.to_numpy()
                assert np.isfinite(values).all() and (values > 0).all()
                assert len(n) == 19 if model == "wide" else np.array_equal(n, BUDGETS)
                mean, bs = values.mean(0), W @ values
                lo, hi = np.quantile(bs, [.025, .975], axis=0)
                curves.extend((label, case, *r) for r in zip(n, mean, lo, hi))
                if model == "ridge":
                    fit(fits, label, case, n, mean, bs, 6336, 63360, int(case == "tail_critical"))
                elif model == "wide":
                    fit(fits, label, case, n, mean, bs)
                else:
                    last[case] = values[:, -1]
            if model == "transformer":
                for a in CASES:
                    for b in CASES:
                        if a == b:
                            continue
                        delta = last[a] - last[b]
                        differences.append((a, b, delta.mean(), *np.quantile(W @ delta, [.025, .975])))
    pd.DataFrame(curves, columns=["model", "condition", "n", "mean", "low", "high"]).to_csv(
        OUT / "curves.csv", index=False)
    pd.DataFrame(differences, columns=["first", "second", "difference", "low", "high"]).to_csv(
        OUT / "transformer_differences.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use completed runs instead of archived measurements.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.fresh and not (DATA / "risk.csv.gz").exists():
        parser.error("Extract the optional data bundle at the repository root, or use make full.")
    risk = gaussian_tables(args.fresh)
    fits = []
    for (panel, case), df in risk.groupby(["panel", "condition"]):
        if panel == 2 and case in PANELS[1]:
            continue
        n, y = df.n.to_numpy(), df.mean_risk.to_numpy()
        h = {"Alpha 0.75": 1, "Critical gamma=3": 4/3}.get(case, 0)
        if panel <= 3:
            fit(fits, "bayes", BAYES[case], n, y, h=h)
            fit(fits, "bayes", BAYES[case], n, y, start=6336, stop=63360, h=h)
        else:
            fit(fits, {4:"mild", 5:"critical", 6:"severe"}[panel], case, n, y, h=h)
    model_tables(args.fresh, fits)
    df = pd.DataFrame(fits, columns=["model", "condition", "start", "stop", "log_power",
                                     "points", "exponent", "low", "high"])
    df.to_csv(OUT / "exponents.csv", index=False)
    print(df[df.start == 6336].pivot(index="condition", columns="model", values="exponent").round(3))


if __name__ == "__main__":
    main()
