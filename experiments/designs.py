"""Generate the balanced source laws, strata and budget grids from their seeds."""
import json
import numpy as np
import pandas as pd
from scipy.stats import qmc

FIXED = {"Standalone": [0.0], "Fixed 5": [0.0, np.pi/36], "Fixed 90": [0.0, np.pi/2]}
TAILS = {"Alpha 0.1": 0.1, "Alpha 0.75": 0.75, "Alpha 1.5": 1.5}
UNIFORM = {"Uniform 2": 2, "Uniform 3": 3}
SMALL = np.arange(60, 3961, 60)
LARGE = np.rint(np.geomspace(6000, 1e12, 67)).astype(np.int64)
EDGES = np.array([0, 1e-8, 1e-6, 1e-4, 1e-3, .01, .1, .4, 1.0])
GAPS = {4: ["Standalone", "beta=0.1", "beta=0.85"],
        5: ["Standalone", "Critical gamma=0.5", "Critical gamma=3"],
        6: ["Full complementarity", "Finite gaps", "Dyadic gaps", "Super-sparse gaps"]}


def gap_grid(panel):
    log_grid = 2 * np.round(np.geomspace(1000 if panel == 4 else 1100, 1e12, 101) / 2)
    grid = np.r_[np.arange(60, 1001, 4), np.arange(10**9, 10**10 + 1, 50000000), log_grid]
    if panel == 4:
        grid = np.r_[grid, np.arange(100000, 1000001, 5000), 10**np.arange(4, 13)]
    if panel == 6:
        grid = np.r_[grid, np.arange(10**11, 10**12 + 1, 15000000000)]
    return np.unique(grid.astype(np.int64))


def uniform(k, batch, slot):
    edges = (np.r_[0., np.geomspace(1e-6, 1., 25)] if k == 2 else
             np.r_[0., 1e-4, 1e-3, .01, .03, np.arange(.1, 1.01, .1)])
    d = k - 1
    lo, hi = edges[slot:slot+2]
    seed = 1900301 + k*100003 + batch*10007 + slot*101
    u = qmc.Sobol(d, scramble=True, seed=seed).random_base2(0)[0]
    radius = (lo**d + u[0]*(hi**d-lo**d))**(1/d)
    face = np.random.default_rng(710003+k*1009+batch*10007+slot*101).integers(d)
    added = np.insert(radius*u[1:], face, radius)
    return [0., *(added*np.pi/2)], hi**d-lo**d


def tail(alpha, batch, slot, mode):
    if mode == "prefix":
        edges, counts = [0., .001, .01, .1, 1.], [2, 2, 4, 8]
        h = np.searchsorted(np.cumsum(counts), slot, side="right")
        u = (slot-sum(counts[:h])+np.random.default_rng(830001+batch*10007).random()) / counts[h]
        lo, hi = edges[h:h+2]
        parts = counts[h]
    elif mode == "coarse":
        lo, hi = EDGES[slot:slot+2]
        u = np.random.default_rng(830001+batch*10007+slot*103).random()
        parts = 1
    else:
        u = np.random.default_rng(443001+batch*10007+slot*101).random()
        if alpha == .75:
            parts = 1
            if slot == 0:
                lo, hi = EDGES[:2]
            else:
                idx, piece = divmod(slot-1, 4)
                a, b = EDGES[idx+1:idx+3]
                lo, hi = a*(b/a)**(piece/4), a*(b/a)**((piece+1)/4)
        else:
            lo, hi, parts = .4, 1., 4
            u = (slot+u)/4
    low = lo**(2*alpha)
    mass = hi**(2*alpha)-low
    return [0., np.pi/2*(low+u*mass)**(1/(2*alpha))], mass/parts


def orientations(grid):
    for case, angles in FIXED.items():
        for rep in range(32 if grid == "prefix" else 8):
            yield case, rep, angles, 1., rep, "fixed"
    for case, alpha in TAILS.items():
        modes = [("prefix", 16, 16)] if grid == "prefix" else {
            .1: [("coarse", 8, 8)], .75: [("fine", 29, 29)],
            1.5: [("coarse", 7, 8), ("fine", 4, 4)]}[alpha]
        for mode, count, stride in modes:
            for batch in range(4):
                for slot in range(count):
                    angles, weight = tail(alpha, batch, slot, mode)
                    yield case, batch, angles, weight, batch*stride+slot, mode
    if grid == "adaptive":
        for case, k in UNIFORM.items():
            for batch in range(4):
                for slot in range(25 if k == 2 else 14):
                    angles, weight = uniform(k, batch, slot)
                    yield case, batch, angles, weight, slot, "uniform"


def bayes_grid():
    rows = []
    for grid in ["prefix", "adaptive"]:
        for case, batch, angles, weight, rep, mode in orientations(grid):
            k = len(angles)
            if grid == "prefix":
                budgets = SMALL
            elif case in UNIFORM:
                budgets = np.r_[12, 20, 30, 40, 50, SMALL, LARGE]
            else:
                budgets = np.r_[10, 20, 30, 40, 50, LARGE]
            run = f"{case.replace(' ', '_')}_{mode}_{batch}_{rep}"
            for i, n in enumerate(np.unique(budgets//k*k)):
                if grid == "prefix":
                    base = 1700003 if case in ("Standalone", "Fixed 90", "Alpha 0.75") else 2700003
                    seed, offset = base+rep*1009, 11*n
                elif case in UNIFORM:
                    seed = 27100003+k*10000019+batch*1000003+rep*10007+i*101
                    offset = 1301
                else:
                    base = 8510003 if mode == "fine" else 7100003
                    seed, offset = base+rep*1009+i*100003, 109
                rows.append((grid, run, case, batch, json.dumps(angles), weight, n, seed, seed+offset))
    return pd.DataFrame(rows, columns=["grid", "file", "condition", "batch", "angles",
                                       "weight", "n", "seed", "integration_seed"])
